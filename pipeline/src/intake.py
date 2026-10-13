"""The fetch stage, made to survive a short outage at a source.

On 04/10 Google News answered nothing for about five minutes while Morocco
and Algeria fetched (04:20 UTC); Tunisia and Iraq, five minutes later, were
fine. Eight outlets that depend on Google News - as their only route, as the
fallback for a blocked site, or as the supplement to a short feed - came back
empty or short, and both pages went out at half size. Tonio, 2026-10-04: one
bad minute must not ruin the day. Designed with Codex (bridge thread
gnews-blip-resilience). Three layers:

1. RETRY LATER IN THE SAME RUN. fetch.py records every Google News query that
   failed its three tries. After the first pass (and the X fetch, which fills
   the wait), only those queries are asked again, at RETRY_AT seconds after
   the fetch began; everything that already succeeded is kept. A source whose
   own site broke outright (403, unreachable) with nothing behind it is
   re-fetched whole. Nothing waits when nothing failed.
2. CARRY OVER. Each source's last good fetch is kept in
   cache/fetched-<country>.json (the workflow's cache carries pipeline/cache
   between runs). A source still failing after the retries gets back its
   snapshot articles that are still inside the window, put through today's
   filters and date gate. With daily runs that restores the older half of the
   48 h window; the newest articles stay missing, which is why -
3. IT STILL COUNTS AS FAILED. A carried-over source is marked degraded in
   source_health and in the run's health file, and the workflow's alert job
   turns the run red (an email), while the page publishes anyway. Recovery and
   remaining damage are separate fields: carrying over hides nothing.

Only a recorded failure counts (Codex): a request that succeeded and found
nothing new - Inkyfada, a post every week or two - is a quiet day, whatever
the snapshot holds.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import fetch

# Seconds after the fetch began at which a retry round starts. 04/10's outage
# lasted under 5 minutes; two rounds cover it with room to spare. A round is
# skipped once DEADLINE has passed, so requests inside a round cannot push
# the build far past it: the job has a 30-minute ceiling, the slowest country
# builds in ~13, and the run's watchdog fires at 25.
RETRY_AT = [float(x) for x in os.getenv("DIGEST_FETCH_RETRY_AT", "150,330").split(",") if x]
DEADLINE = float(os.getenv("DIGEST_FETCH_RETRY_DEADLINE", "420"))
# No new request starts after this. Every retry is ONE recorded request (one
# Google News query, or one site's primary feed) - never a whole source with
# all its queries - and the check runs before each, so a request already
# running (3 tries, 12 s timeouts, ~1.5 min at worst) is the only overrun:
# recovery ends by ~10 min after the fetch began.
HARD_STOP = DEADLINE + 90
SNAPSHOT_FIELDS = ("url", "title", "summary", "published_at", "image_url", "via_gnews",
                   "section", "time_fixed")
MAX_SUMMARY = 1000


class Fetched:
    """What the first pass got, per source, in config order."""

    def __init__(self, sources: list[dict], started: float):
        self.sources = sources
        self.started = started
        self.items: dict[str, list[dict]] = {s["id"]: [] for s in sources}
        self.retried: set[str] = set()


def first_pass(sources: list[dict], window: int, safe_fetch) -> Fetched:
    fetch.reset_failures()
    got = Fetched(sources, time.monotonic())
    with ThreadPoolExecutor(max_workers=6) as pool:
        for source, items in pool.map(lambda s: (s, safe_fetch(s, window)), sources):
            got.items[source["id"]] = items
            print(f"       {source['id']:14s} {len(items):4d}")
    return got


def load_snapshot(path: Path) -> dict[str, list[dict]]:
    """Missing or unreadable means no carry-over, never an error."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, dict):
        return {}
    out = {}
    for sid, rows in sources.items():
        if not isinstance(rows, list):
            continue
        items = []
        for r in rows:
            if not isinstance(r, dict) or not isinstance(r.get("url"), str):
                continue
            # Field types too: one bad row must not abort carry-over (Codex).
            if any(r.get(k) is not None and not isinstance(r.get(k), str)
                   for k in ("title", "summary", "image_url", "section")):
                continue
            if any(r.get(k) is not None and not isinstance(r[k], bool)
                   for k in ("via_gnews", "time_fixed")):
                continue
            try:
                pub = datetime.fromisoformat(r["published_at"])
            except (KeyError, TypeError, ValueError):
                continue
            if pub.tzinfo is None:
                continue
            items.append({k: r.get(k) for k in SNAPSHOT_FIELDS} | {"published_at": pub})
        out[sid] = items
    return out


def _raw(it: dict) -> dict:
    r = {k: it.get(k) for k in SNAPSHOT_FIELDS}
    r["summary"] = (r.get("summary") or "")[:MAX_SUMMARY]
    if isinstance(r["published_at"], datetime):
        r["published_at"] = r["published_at"].isoformat()
    return r


def _expected(source: dict, snapshot: dict, window: int) -> list[dict]:
    """The snapshot's articles for this source that are still inside the
    window under today's config - what a working fetch would return again."""
    rows = snapshot.get(source["id"]) or []
    return fetch.finish(source, [dict(r) for r in rows], window) if rows else []


def _degraded(got: Fetched) -> dict[str, str]:
    """Sources with a recorded failure still open - nothing else."""
    out = {}
    for s in got.sources:
        fails = fetch.failures(s["id"])
        if fails:
            what = "Google News" if fails[0].get("method") == "gnews" else "the site"
            out[s["id"]] = (f"{what} failed ({len(fails)} request"
                            f"{'' if len(fails) == 1 else 's'}; "
                            f"{fails[0].get('_route', '?')}: {fails[0].get('_reason')})")
    return out


def _retry(source: dict, got: Fetched, window: int, safe_fetch) -> None:
    sid = source["id"]
    got.retried.add(sid)
    failed = fetch.pop_failures(sid)
    for i, f in enumerate(failed):
        if time.monotonic() - got.started > HARD_STOP:
            fetch.restore_failures(sid, failed[i:])
            return
        raw = fetch.retry_failed({**f, "_deadline": got.started + HARD_STOP}, window)
        if raw:
            have = {fetch._title_key(it.get("title")) for it in got.items[sid]}
            got.items[sid].extend(fetch.finish(source, raw, window, have))
        elif f.get("_route") == "primary" and f.get("method") != "gnews":
            # A site's own feed, empty again: failed again, or now reachable
            # and quiet? Google News records its own; ask the probe here.
            why = fetch._diagnose(source)
            if not why.startswith("HTTP 200 from"):
                fetch.restore_failures(sid, [{**f, "_reason": why}])


def recover(got: Fetched, window: int, snapshot_path: Path, safe_fetch
            ) -> tuple[list[dict], list[dict]]:
    """Retry, carry over, save the snapshot. Returns (items, source_health)."""
    snapshot = load_snapshot(snapshot_path)
    by_id = {s["id"]: s for s in got.sources}
    degraded = _degraded(got)
    first_reasons = dict(degraded)
    for at in RETRY_AT:
        # Elapsed time, not the schedule: a slow first pass or X fetch can
        # already have used the budget (Codex).
        if not degraded or at > DEADLINE or time.monotonic() - got.started > DEADLINE:
            break
        wait = got.started + at - time.monotonic()
        if wait > 0:
            print(f"       fetch: {len(degraded)} source(s) failed "
                  f"({', '.join(sorted(degraded))}); retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda sid: _retry(by_id[sid], got, window, safe_fetch),
                          list(degraded)))
        before, degraded = degraded, _degraded(got)
        for sid in before:
            if sid not in degraded:
                print(f"       fetch: {sid} recovered on retry "
                      f"({len(got.items[sid])} items)", flush=True)

    carried: dict[str, list[dict]] = {}
    for sid in degraded:
        have = {fetch._title_key(it.get("title")) for it in got.items[sid]}
        live = {it["url_hash"] for it in got.items[sid]}
        extra = [it for it in _expected(by_id[sid], snapshot, window)
                 if fetch._title_key(it.get("title")) not in have
                 and it["url_hash"] not in live]
        for it in extra:
            it["carried_over"] = True
        carried[sid] = extra
        print(f"       fetch: {sid} STILL FAILING - {degraded[sid]}; carried over "
              f"{len(extra)} article(s) from the last run", flush=True)

    # The snapshot: today's live items for a source that worked; for one that
    # is still failing, what it had plus anything live - never a degraded
    # fetch in place of a good one. Raw fields only, so the next run reapplies
    # its own config.
    snap = {}
    for s in got.sources:
        sid = s["id"]
        rows = [_raw(it) for it in got.items[sid]]
        if sid in degraded:
            rows += [_raw(it) for it in carried.get(sid, [])]
        snap[sid] = rows
    try:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(json.dumps({"sources": snap}, ensure_ascii=False))
    except OSError as exc:  # noqa: BLE001 - a lost snapshot costs only tomorrow's safety net
        print(f"       fetch: snapshot not written: {exc}")

    items, health = [], []
    for s in got.sources:
        sid = s["id"]
        live, extra = got.items[sid], carried.get(sid, [])
        items.extend(live + extra)
        fails = fetch.failures(sid)
        health.append({
            "id": sid, "name": s["name"], "count": len(live) + len(extra),
            # `count` is what the page shows; `fresh` is what today's fetch
            # actually got (Codex: carried articles must not hide an outage).
            "fresh": len(live),
            "degraded": sid in degraded,
            # Which kind of request is still failing: an outage of Google
            # News shows up as `google_news` at several outlets at once.
            **({"failure": "google_news" if any(f.get("method") == "gnews" for f in fails)
                else "site"} if sid in degraded else {}),
            "retried": sid in got.retried,
            "carried": len(extra),
            **({"reason": degraded.get(sid) or first_reasons[sid]}
               if sid in first_reasons else {}),
        })
    return items, health


def dedupe_resolved(items: list[dict]) -> tuple[list[dict], int]:
    """After enrichment, one article reached twice - a live item and a carried
    one, or two Google News links to the same page - shares its resolved URL.
    The dedupe before enrichment could not see that (Google links differ, and
    url_hash stays the discovery URL). Live items win over carried ones."""
    def key(it: dict) -> str:
        # Host is case-insensitive; path and query are not (Codex).
        u = urlsplit((it.get("url") or "").strip())
        host = u.netloc.lower().removeprefix("www.")
        return f"{host}{u.path.rstrip('/')}?{u.query}"

    seen, out = set(), []
    for it in sorted(items, key=lambda it: bool(it.get("carried_over"))):
        k = key(it)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    order = {id(it): i for i, it in enumerate(items)}
    out.sort(key=lambda it: order[id(it)])
    return out, len(items) - len(out)
