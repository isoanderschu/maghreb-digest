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

import browser
import sys
import time
from collections import defaultdict
import threading
from urllib.parse import urlparse

import requests

from fetch import HEADERS, TIMEOUT, _SESSION, _clean, _get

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

# Hard per-item bounds. These exist because a wall-clock deadline checked
# BETWEEN items cannot stop a single item that blocks forever, and two ways of
# doing that were caught in a faulthandler dump after the 2026-08-11 cron burned
# 29.5 minutes on 317 articles and was killed by the job timeout:
#
#   1. Body extraction (trafilatura). Removed outright - see enrich_item.
#   2. socket.readinto on a response body. requests' `timeout` is per-socket
#      operation, not total: a server that trickles bytes resets it forever, so
#      the read must be streamed against our own running total.
MAX_HTML_BYTES = 1_500_000
READ_DEADLINE = 15.0


def _host_of(url: str) -> str:
    return urlparse(url).netloc.lower()


# Metadata lives in <head>. Bounding what the regexes below see is not an
# optimisation, it is the fix for the pipeline's worst bug.
HEAD_LIMIT = 200_000
_TAG_LIMIT = 4000


def _head_of(html: str) -> str:
    """The document head, or a bounded prefix if there is no </head>."""
    cut = html.lower().find("</head>")
    return html[: cut if 0 <= cut <= HEAD_LIMIT else HEAD_LIMIT]


_META_TAG = re.compile(rf"<meta\b[^>]{{0,{_TAG_LIMIT}}}>", re.I)
_ATTR = re.compile(
    r"""(property|name|content)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.I
)


def _meta(html: str, *names: str) -> str | None:
    """Pull the first matching og:/twitter:/name meta tag.

    Parses each <meta> tag INDEPENDENTLY and only within <head>. The previous
    version ran a pattern shaped like

        <meta[^>]+content=["'](.*?)["'][^>]*property=["']og:image["']

    over the whole document with re.DOTALL. That lazy `.*?` expands across the
    entire page for every `<meta` occurrence, and each expansion retries the
    tail - classic catastrophic backtracking, O(n^2) per tag. On a 400 kB page
    with a few dozen meta tags it burns CPU effectively forever, at 100% of a
    core, holding the GIL and starving every other thread. That is what killed
    the 2026-08-11 cron: 29.5 minutes, no output, job cancelled. It is also why
    two other suspects looked guilty in stack dumps - they were merely the
    threads that happened to be sampled while this one hogged the interpreter.

    Tag-at-a-time matching is linear and cannot backtrack across the document.
    """
    wanted = [n.lower() for n in names]
    found: dict[str, str] = {}
    for tag in _META_TAG.finditer(_head_of(html)):
        key = content = None
        for m in _ATTR.finditer(tag.group(0)):
            attr = m.group(1).lower()
            value = m.group(2) or m.group(3) or m.group(4) or ""
            if attr == "content":
                content = value
            else:
                key = value.strip().lower()
        if key and content and key in wanted and key not in found:
            cleaned = _clean(content)
            if cleaned and cleaned.strip():
                found[key] = cleaned
    for name in wanted:                     # caller's order is a preference order
        if name in found:
            return found[name]
    return None


_LD_BLOCK = re.compile(
    r'<script[^>]{0,%d}type=["\']application/ld\+json["\'][^>]{0,%d}>(.*?)</script>'
    % (_TAG_LIMIT, _TAG_LIMIT),
    re.I | re.S,
)


def _jsonld(html: str) -> dict:
    """First NewsArticle-ish JSON-LD block, if any. Bounded to <head>."""
    for m in _LD_BLOCK.finditer(_head_of(html)):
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


def _is_challenge(html: str) -> bool:
    """A Cloudflare interstitial, not the page. Checked before the browser
    fallback so a 200 carrying a stub does not count as success - several of
    these hosts answer 200 with "Un instant..." rather than 403."""
    return browser._is_challenge(html[:4000])


def _fetch_html(url: str, use_browser: bool = False) -> str | None:
    """Fetch a page with a TOTAL byte and time bound. None on any failure.

    Tries `requests` first, then falls back to `urllib` on failure. This is not
    redundancy for its own sake: Cloudflare fingerprints the TLS ClientHello, and
    urllib3 (what requests uses) presents one that several publishers' Cloudflare
    configs 403 - TelQuel and SNRT among them - while Python's stdlib urllib
    presents a different one that the same host lets through. Measured: TelQuel
    and SNRT article pages return 403 to requests and 200 to urllib with the
    identical User-Agent, so every one of their stories was losing its og:image.
    The fallback recovers those without a heavier scraping dependency.
    """
    html = _fetch_requests(url)
    if html is not None and not _is_challenge(html):
        return html
    alt = _fetch_urllib(url)
    if alt is not None and not _is_challenge(alt):
        return alt
    # Both plain clients were refused or handed back an interstitial. A source
    # marked `browser: true` gets one more try with a real engine, which is the
    # only thing SNRT and Yabiladi accept. Everything else keeps the old
    # behaviour exactly, including returning a challenge page rather than None
    # - some callers only want og:image and a stub is no worse than nothing.
    if use_browser:
        rendered = browser.fetch(url)
        if rendered is not None:
            return rendered
    return html if html is not None else alt


def _fetch_requests(url: str) -> str | None:
    """`requests` with a TOTAL byte and time bound. None on any failure.

    requests' `timeout` is per-socket-operation, so a server that trickles bytes
    keeps resetting it and the read never ends - one such read was caught
    blocking a worker in a faulthandler dump. Streaming with our own running
    total is the only way to bound it.
    """
    r = None
    try:
        r = _SESSION.get(
            url, headers=HEADERS, timeout=TIMEOUT, stream=True, allow_redirects=True
        )
        r.raise_for_status()
        deadline = time.monotonic() + READ_DEADLINE
        chunks, total = [], 0
        for chunk in r.iter_content(chunk_size=65_536):
            chunks.append(chunk)
            total += len(chunk)
            if total >= MAX_HTML_BYTES or time.monotonic() >= deadline:
                break
        raw = b"".join(chunks)
        # r.encoding is set from headers; apparent_encoding would sniff the whole
        # body, which is slow and unnecessary for metadata.
        return raw.decode(r.encoding or "utf-8", errors="replace")
    except Exception:
        return None
    finally:
        if r is not None:
            try:
                r.close()
            except Exception:
                pass


def _fetch_urllib(url: str) -> str | None:
    """Same bounds, via stdlib urllib - a different TLS fingerprint that gets
    past the Cloudflare configs which 403 requests. The byte/time bound is kept
    by reading in capped chunks against a deadline."""
    import urllib.request

    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            deadline = time.monotonic() + READ_DEADLINE
            chunks, total = [], 0
            while total < MAX_HTML_BYTES and time.monotonic() < deadline:
                chunk = r.read(65_536)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            charset = r.headers.get_content_charset() or "utf-8"
        return b"".join(chunks).decode(charset, errors="replace")
    except Exception:
        return None


def enrich_item(item: dict) -> dict:
    """Fetch the article page and fill in missing fields. Never raises."""
    url = item["url"]

    if item.get("via_gnews"):
        resolved = resolve_gnews_url(url)
        if resolved:
            item["url"] = url = resolved
            item["resolved"] = True

    # A browser source is the exception to resolve_only. That mode exists
    # because a tier-C publisher's page cannot be fetched at all, so trying is
    # 40 slow seconds for nothing - but SNRT's pages DO answer Chromium, and
    # they are the only place its section is written down. Discovery still goes
    # through Google News (its sitemap and RSS are 403 even through a cleared
    # browser context; only article pages and robots.txt answer), so this is
    # the one path to that metadata. Guarded on the link having actually
    # resolved: fetching a news.google.com redirect gains nothing.
    if item.get("browser") and browser.available() and "news.google." not in url:
        pass
    elif item.get("enrich_mode") == "resolve_only":
        item.setdefault("body", item.get("summary", ""))
        return item

    html = _fetch_html(url, use_browser=bool(item.get("browser")))
    if html is None:
        return item
    ld = _jsonld(html)

    # The section, where the page carries one. SNRT publishes every article at
    # /[lang]/article/<id> with no section in the URL and no section in any feed
    # we can reach, so its JSON-LD articleSection is the ONLY structural handle
    # that source gives us - and it is a good one (سياسة / رياضة / مجتمع /
    # اقتصاد / فن وثقافة). run.py applies the source's own include/exclude spec
    # to this after enrichment, because it cannot be known at fetch time.
    if not item.get("section"):
        sec = ld.get("articleSection") or _meta(html, "article:section")
        if isinstance(sec, list):
            sec = sec[0] if sec else None
        if isinstance(sec, str) and sec.strip():
            item["section"] = sec.strip()[:60]

    if not item.get("title"):
        item["title"] = (
            _meta(html, "og:title", "twitter:title")
            or _clean(ld.get("headline"))
            or _clean((re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S) or [None, ""])[1])
        )
        # Per-source masthead suffix on og:title, e.g. El Khabar's
        # "... - الوطن : الخبر" / "... - Nation : El Khabar" (config title_strip).
        if item.get("title_strip") and item["title"]:
            item["title"] = re.sub(item["title_strip"], "", item["title"]).strip()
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

    # NO body extraction. trafilatura is deliberately not used here.
    #
    # It was the cause of every runaway this pipeline has had. A faulthandler
    # dump caught a worker wedged in trafilatura.main_extractor._extract - pure
    # CPU holding the GIL, which starves every other thread in the process, so
    # the run crawls and no Python-level timeout can fire. That is what killed
    # the 2026-08-11 cron at the 30-minute ceiling with no output, and it is not
    # fixable from outside: a size cap does not help (a 36-page timing sample
    # showed median 0.03s, so the pathological case is not about size), and
    # moving it to a child process only moved the starvation one level down.
    #
    # What we lose is modest: og:description above already yields 200-400
    # characters, several feeds carry more (SNRT ~1,286), and clustering was
    # verified good on exactly that input. A reliable digest is worth more than
    # slightly fuller body text.
    if not item.get("body"):
        item["body"] = item.get("summary", "")
    return item


def _drain(batch: list[dict], deadline_at: float, done: list[int]) -> None:
    """Enrich a host's slice sequentially, recording progress as it goes.

    Checks the deadline BEFORE each item, which bounds the overshoot to one
    in-flight request. It cannot bound the request itself - see the per-item
    caps at the top of this module for why that has to be handled separately.

    Appends to `done` rather than returning, because the caller abandons slow
    threads instead of collecting their results.
    """
    for item in batch:
        if time.monotonic() >= deadline_at:
            return  # remaining items keep their feed-level data
        try:
            enrich_item(item)
            done.append(1)
        except Exception:
            pass  # item keeps its feed-level data


def _enrich_in_threads(
    items: list[dict], deadline_seconds: float
) -> tuple[int, int, int]:
    """Run the thread fan-out. Returns (filled, hosts, stuck)."""
    by_host: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        url = item.get("url") or ""
        # Google News items are keyed by their PUBLISHER, not by news.google.com.
        # Keyed by host they all landed in one host's three slices: on the
        # 2026-09-24 Tunisia audit 330 items from five outlets queued behind
        # each other, the 300s deadline expired, and 277 kept title-only data.
        # The slow part is the publisher's page (often through Chromium), so
        # politeness belongs to the publisher anyway.
        key = f"gnews:{item.get('source_id')}" if "news.google." in url else _host_of(url)
        by_host[key].append(item)

    # PER_HOST independent slices per host: politeness without locking.
    batches = [
        group[offset::PER_HOST]
        for group in by_host.values()
        for offset in range(PER_HOST)
        if group[offset::PER_HOST]
    ]

    deadline_at = time.monotonic() + deadline_seconds
    done: list[int] = []      # append-only; list.append is atomic under the GIL
    threads = [
        threading.Thread(target=_drain, args=(b, deadline_at, done), daemon=True)
        for b in batches
    ]
    for t in threads:
        t.start()
    for t in threads:
        remaining = deadline_at - time.monotonic()
        if remaining <= 0:
            break
        t.join(timeout=remaining)
    return len(done), len(by_host), sum(1 for t in threads if t.is_alive())


def enrich_all(
    items: list[dict],
    verbose: bool = True,
    deadline_seconds: float = DEADLINE_SECONDS,
) -> list[dict]:
    """Enrich in parallel, hard-bounded by a wall-clock deadline.

    Enrichment only ADDS body text and images on top of what the feed already
    gave us, so it must never hold up the digest. Getting that guarantee took
    several attempts and the dead ends are worth recording, because each looked
    like the answer:

      1. A per-host semaphore deadlocked the pool - threads waiting on a lock
         cannot be cancelled, so the deadline was silently ignored.
      2. Per-host slices with a deadline checked between items fixed that, but a
         SINGLE item could still block forever: `requests` timeouts are per
         socket operation, so a server trickling bytes never trips them. That is
         what the streaming bound in _fetch_html is for, and it is the fix that
         actually mattered - measured per-item cost across all hosts is now
         0.05-8.4s, ~54s of real work for a full day's articles.
      3. Running the whole stage in a killable child process. Abandoned: the
         child's own stragglers starve its result write exactly as they starve
         anything else, so it never delivered - it just moved the hang one level
         down while losing all enrichment.

    Workers are DAEMON threads: a ThreadPoolExecutor's threads are non-daemon and
    concurrent.futures joins them atexit, so one stuck thread keeps the process
    alive - which is how the 2026-08-11 cron burned 29.5 minutes and got killed
    with no output at all. Daemon threads can be abandoned; run.py additionally
    arms a faulthandler watchdog so a future hang dumps every stack and fails
    fast instead of silently.

    enrich_item mutates in place, so `items` is always the complete result set;
    the deadline only decides how many got filled in.
    """
    started = time.monotonic()
    if not items:
        return items

    filled, hosts, stuck = _enrich_in_threads(items, deadline_seconds)

    if verbose:
        skipped = len(items) - filled
        note = f", {skipped} kept feed-level data" if skipped else ""
        extra = f", {stuck} slice(s) abandoned at deadline" if stuck else ""
        print(
            f"    enriched {filled}/{len(items)} across {hosts} hosts "
            f"in {time.monotonic() - started:.0f}s{note}{extra}",
            flush=True,
        )
    return items
