"""Article-page enrichment.

Fills in what the feed/sitemap didn't give us: title, description, image, body.

Paywalled pages still expose og:title / og:description / JSON-LD because
publishers need them for search and social, so even a hard paywall yields a
usable ~200-400 chars. We take what is publicly rendered and do not attempt
to defeat paywalls.
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from urllib.parse import urlparse

import requests

from fetch import HEADERS, TIMEOUT, _clean, _get

# Politeness is achieved by PARTITIONING work per host, not by locking.
#
# The first version used a per-host semaphore and a shared worker pool. A stack
# dump of a stuck run showed why that was wrong: 8 of 12 workers were parked in
# threading.acquire waiting on the semaphore while only 3 were doing network
# I/O. Hespress alone contributes ~76 items, so at 2 concurrent that is 38
# sequential rounds - and a worker blocked on a lock still occupies a pool slot.
#
# It also broke the deadline: a thread blocked on acquire cannot be cancelled,
# so the pool could never drain and the wall-clock budget was silently ignored.
#
# Now each host gets PER_HOST tasks that walk their own slice sequentially.
# No worker ever waits on a lock, per-host concurrency is bounded by
# construction, and total parallelism scales with the number of publishers.
PER_HOST = 3
BODY_LIMIT = 4000
# A daily cron must finish. Enrichment only adds body text and images on top of
# the feed, so it is the right thing to time-box.
DEADLINE_SECONDS = 150.0


def _host_of(url: str) -> str:
    return urlparse(url).netloc.lower()


def _meta(html: str, *names: str) -> str | None:
    """Pull the first matching og:/twitter:/name meta tag."""
    for name in names:
        for attr in ("property", "name"):
            m = re.search(
                rf'<meta[^>]+{attr}=["\']{re.escape(name)}["\'][^>]*content=["\'](.*?)["\']',
                html,
                re.I | re.S,
            )
            if not m:
                m = re.search(
                    rf'<meta[^>]+content=["\'](.*?)["\'][^>]*{attr}=["\']{re.escape(name)}["\']',
                    html,
                    re.I | re.S,
                )
            if m and m.group(1).strip():
                return _clean(m.group(1))
    return None


def _jsonld(html: str) -> dict:
    """First NewsArticle-ish JSON-LD block, if any."""
    for m in re.finditer(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        re.I | re.S,
    ):
        try:
            data = json.loads(m.group(1).strip())
        except Exception:
            continue
        for node in data if isinstance(data, list) else [data]:
            if not isinstance(node, dict):
                continue
            if "Article" in str(node.get("@type", "")):
                return node
            if isinstance(node.get("@graph"), list):
                for g in node["@graph"]:
                    if isinstance(g, dict) and "Article" in str(g.get("@type", "")):
                        return g
    return {}


# Google removed the publisher URL from the Google News article page: the
# `data-n-a-sg` / `data-n-a-ts` signature markers this technique depended on are
# gone, and no non-Google URL survives anywhere in the payload. Verified against
# a live article - consent cookies do not bring them back.
#
# Rather than delete the code (Google may restore it, and we would want it), the
# resolver probes a few times per run and switches itself off once it is clear
# it is not working. That saves ~114 pointless round trips on a Morocco run.
_RESOLVE_PROBES = 3
_resolve_state = {"attempts": 0, "successes": 0, "enabled": True}


def resolution_status() -> str:
    st = _resolve_state
    if st["attempts"] == 0:
        return "not attempted"
    return (
        f"{st['successes']}/{st['attempts']} resolved"
        f"{'' if st['enabled'] else ' - disabled after probe'}"
    )


def resolve_gnews_url(gnews_url: str) -> str | None:
    """Resolve a Google News redirect to the publisher URL.

    Two-step: scrape the signature/timestamp off the article page, then POST to
    Google's batchexecute endpoint. Undocumented, and currently non-functional -
    see the note above. Callers must treat None as normal and fall back to the
    Google News link, which still redirects correctly in a browser.
    """
    st = _resolve_state
    if not st["enabled"]:
        return None
    st["attempts"] += 1
    try:
        blob = gnews_url.split("/articles/")[1].split("?")[0]
        r = _get(gnews_url)
        if r is None:
            return None
        sig = re.search(r'data-n-a-sg="([^"]+)"', r.text)
        ts = re.search(r'data-n-a-ts="([^"]+)"', r.text)
        if not (sig and ts):
            return None
        payload = json.dumps(
            [[["Fbv4je", json.dumps(
                ["garturlreq", [["X", "X", ["X", "X"], None, None, 1, 1, "US:en",
                                None, 1, None, None, None, None, None, 0, 1],
                 "X", "X", 1, [1, 1, 1], 1, 1, None, 0, 0, None, 0],
                 blob, int(ts.group(1)), sig.group(1)]
            ), None, "generic"]]]
        )
        resp = requests.post(
            "https://news.google.com/_/DotsSplashUi/data/batchexecute",
            data={"f.req": payload},
            headers={**HEADERS, "Content-Type": "application/x-www-form-urlencoded;charset=utf-8"},
            timeout=TIMEOUT,
        )
        m = re.search(r'https?://(?!news\.google)[^\\"\s]+', resp.text)
        if m:
            st["successes"] += 1
            return m.group(0)
        return None
    except Exception:
        return None
    finally:
        # Once we have probed enough times with nothing to show, stop paying
        # two round trips per article for a technique that is not working.
        if st["enabled"] and st["attempts"] >= _RESOLVE_PROBES and st["successes"] == 0:
            st["enabled"] = False


def enrich_item(item: dict) -> dict:
    """Fetch the article page and fill in missing fields. Never raises."""
    url = item["url"]

    if item.get("via_gnews"):
        resolved = resolve_gnews_url(url)
        if resolved:
            item["url"] = url = resolved
            item["resolved"] = True

    # Measured: fetching a Cloudflare-blocked host costs ~40s per article and
    # returns nothing. Skipping it took the Morocco run from >15min to ~1min.
    if item.get("enrich_mode") == "resolve_only":
        item.setdefault("body", item.get("summary", ""))
        return item

    r = _get(url)
    if r is None:
        return item
    html = r.text
    ld = _jsonld(html)

    if not item.get("title"):
        item["title"] = (
            _meta(html, "og:title", "twitter:title")
            or _clean(ld.get("headline"))
            or _clean((re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S) or [None, ""])[1])
        )
    if not item.get("summary"):
        item["summary"] = (
            _meta(html, "og:description", "twitter:description", "description")
            or _clean(ld.get("description"))
            or ""
        )
    if not item.get("image_url"):
        img = _meta(html, "og:image", "twitter:image")
        if not img:
            raw = ld.get("image")
            if isinstance(raw, str):
                img = raw
            elif isinstance(raw, dict):
                img = raw.get("url")
            elif isinstance(raw, list) and raw:
                img = raw[0].get("url") if isinstance(raw[0], dict) else raw[0]
        item["image_url"] = img

    # Full body: better clustering signal where we can get it.
    try:
        import trafilatura

        body = trafilatura.extract(html, include_comments=False, include_tables=False)
        if body:
            item["body"] = re.sub(r"\s+", " ", body).strip()[:BODY_LIMIT]
    except Exception:
        pass

    if not item.get("body"):
        item["body"] = item.get("summary", "")
    return item


def _drain(batch: list[dict], deadline_at: float) -> int:
    """Enrich a host's slice sequentially. Returns how many succeeded.

    Checks the deadline BEFORE each item. The as_completed timeout in
    enrich_all only stops the *caller* waiting - the worker threads themselves
    are not interruptible and kept fetching long past it (a GitHub runner hit
    697s against a 420s deadline, because publishers answer a datacenter IP far
    slower than a residential one). Checking here bounds the overshoot to one
    in-flight request instead of a whole slice.
    """
    filled = 0
    for item in batch:
        if time.monotonic() >= deadline_at:
            break  # remaining items keep their feed-level data
        try:
            enrich_item(item)
            filled += 1
        except Exception:
            pass  # item keeps its feed-level data
    return filled


def enrich_all(
    items: list[dict],
    verbose: bool = True,
    deadline_seconds: float = DEADLINE_SECONDS,
) -> list[dict]:
    """Enrich in parallel, at most PER_HOST concurrent requests per publisher.

    Bounded by a wall-clock deadline. Enrichment is an ENHANCEMENT - it adds
    body text and images on top of what the feed already gave us - so a slow
    publisher must never hold up the digest. Anything not enriched keeps its
    feed-level data and still appears, and the run says how many.

    enrich_item mutates in place, so `items` is always the complete result set;
    the deadline only decides how many got filled in.
    """
    started = time.monotonic()

    by_host: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_host[_host_of(item.get("url") or "")].append(item)

    # PER_HOST independent slices per host: politeness without locking.
    batches = [
        group[offset::PER_HOST]
        for group in by_host.values()
        for offset in range(PER_HOST)
        if group[offset::PER_HOST]
    ]

    deadline_at = started + deadline_seconds
    filled = 0
    counted: set = set()
    pool = ThreadPoolExecutor(max_workers=max(1, len(batches)))
    try:
        futures = [pool.submit(_drain, b, deadline_at) for b in batches]
        try:
            # The +30 grace exists because _drain now enforces the deadline
            # itself; this outer timeout is only the backstop for a single
            # request hanging past it.
            for fut in as_completed(futures, timeout=deadline_seconds + 30):
                filled += fut.result()
                counted.add(fut)
        except FuturesTimeoutError:
            # Only futures as_completed had NOT already yielded - a previous
            # version re-summed every done future here and reported
            # "enriched 398/210, -188 kept feed-level data".
            for f in futures:
                if f.done() and not f.cancelled() and f not in counted:
                    filled += f.result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if verbose:
        skipped = len(items) - filled
        note = f", {skipped} kept feed-level data" if skipped else ""
        print(
            f"    enriched {filled}/{len(items)} across {len(by_host)} hosts "
            f"in {time.monotonic() - started:.0f}s{note}",
            flush=True,
        )
    return items
