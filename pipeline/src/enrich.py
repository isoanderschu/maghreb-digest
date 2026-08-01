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
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from fetch import HEADERS, TIMEOUT, _clean, _get

MAX_WORKERS = 5
BODY_LIMIT = 4000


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


def enrich_all(items: list[dict], verbose: bool = True) -> list[dict]:
    """Enrich in parallel. Politeness: modest worker count, small stagger."""
    out = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {}
        for i, it in enumerate(items):
            if i % MAX_WORKERS == 0:
                time.sleep(0.15)
            futures[pool.submit(enrich_item, it)] = it
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                out.append(fut.result())
            except Exception:
                out.append(futures[fut])
            if verbose and done % 25 == 0:
                print(f"    enriched {done}/{len(items)}", flush=True)
    return out
