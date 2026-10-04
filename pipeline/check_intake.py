"""Offline regression checks for the fetch-stage retries and carry-over
(src/intake.py). No network and no paid calls: every HTTP request is answered
by a fake session. Run: python3 pipeline/check_intake.py

Covers the 04/10 Google News outage and the five cases Codex raised in bridge
thread gnews-blip-resilience (turn 004).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import fetch  # noqa: E402
import intake  # noqa: E402

NOW = datetime.now(timezone.utc)


def rss(items: list[tuple[str, str]]) -> bytes:
    rows = "".join(
        f"<item><title>{t}</title><link>{u}</link>"
        f"<pubDate>{format_datetime(NOW - timedelta(hours=2))}</pubDate></item>"
        for t, u in items)
    return f'<?xml version="1.0"?><rss version="2.0"><channel>{rows}</channel></rss>'.encode()


class Resp:
    def __init__(self, status: int, body: bytes):
        self.status_code, self.content = status, body
        self.text = body.decode(errors="replace")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise fetch.requests.HTTPError(str(self.status_code))


class FakeClock:
    """Each request costs `per_request` seconds of pretend time."""

    def __init__(self, per_request: float):
        self.t, self.per_request, self.late = 1000.0, per_request, 0
        self.hard_stop_at = None

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0)


class FakeSession:
    """Answers by URL substring. `google` is 'ok', 'down', 'html' or 'empty'."""

    def __init__(self, clock: FakeClock | None = None):
        self.google = "ok"
        self.calls = 0
        self.clock = clock

    def get(self, url, *a, **k):
        self.calls += 1
        if self.clock:
            if self.clock.hard_stop_at and self.clock.t > self.clock.hard_stop_at \
                    and "news.google.com" in url:
                self.clock.late += 1
            self.clock.t += self.clock.per_request
        if "news.google.com" in url:
            if self.google == "empty":
                return Resp(200, rss([]))
            if self.google == "down":
                raise fetch.requests.exceptions.RetryError("simulated outage")
            if self.google == "html":
                return Resp(200, b"<html><body>consent</body></html>")
            tag = url.split("site%3A", 1)[-1].split("%20", 1)[0]
            return Resp(200, rss([(f"{tag} story {i}", f"https://news.google.com/{tag}/{i}")
                                  for i in range(3)]))
        if "blocked.example" in url:
            return Resp(403, b"forbidden")
        if "quiet.example" in url:
            return Resp(200, rss([]))
        if "short.example" in url:
            return Resp(200, rss([("short own story", "https://short.example/a")]))
        if "tpl.example" in url:
            sec = url.rsplit("/", 1)[-1]
            return Resp(200, rss([(f"{sec} story", f"https://tpl.example/{sec}/1")]))
        return Resp(404, b"")


def src(id_, **kw):
    return {"id": id_, "name": id_, "alignment": "test", "lang": "fr", **kw}


SOURCES = [
    src("gonly", method="gnews", query="site:gonly.example"),
    src("short", method="rss", url="https://short.example/feed",
        supplement_method="gnews", query="site:short.example"),
    src("ina_like", method="rss", url="https://blocked.example/feed",
        supplement_method="gnews", query="site:inalike.example"),
    src("broken", method="rss", url="https://blocked.example/feed2"),
    src("quiet", method="rss", url="https://quiet.example/feed"),
    src("tpl", method="rss", sections={"feed_template": "https://tpl.example/{section}",
                                       "include": ["politics", "economy"]}),
]

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(' - ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILED.append(name)


def run(session: FakeSession, snapshot: Path, sources=None, started_ago: float = 0.0,
        flip_after_first_pass: str | None = None):
    sources = sources or SOURCES
    fetch._SESSION = session

    def safe(s, w):
        try:
            return fetch.fetch_source(s, w)
        except Exception as exc:  # noqa: BLE001
            print("    fetch error", s["id"], exc)
            return []

    got = intake.first_pass(sources, 48, safe)
    got.started -= started_ago
    if flip_after_first_pass:
        session.google = flip_after_first_pass
    items, health = intake.recover(got, 48, snapshot, safe)
    return items, {h["id"]: h for h in health}


def main() -> None:
    # No real waiting: retry rounds and fetch_gnews's own back-off sleep.
    fetch.time.sleep = lambda s: None
    intake.RETRY_AT, intake.DEADLINE, intake.HARD_STOP = [1.0, 2.0], 60.0, 90.0
    tmp = Path(tempfile.mkdtemp())
    snap = tmp / "fetched.json"

    print("normal day")
    s = FakeSession()
    items, h = run(s, snap)
    check("nothing degraded except the broken site",
          [k for k, v in h.items() if v["degraded"]] == ["broken"], str(h))
    check("quiet source is not a failure", not h["quiet"]["degraded"])
    check("INA-like: blocked feed + working Google News is fine", not h["ina_like"]["degraded"]
          and h["ina_like"]["count"] == 3)

    print("Google News down during the first pass, back for the retry")
    s = FakeSession(); s.google = "down"
    items, h = run(s, snap, flip_after_first_pass="ok")
    check("gnews-only source recovered", h["gonly"]["retried"] and not h["gonly"]["degraded"]
          and h["gonly"]["count"] == 3, str(h["gonly"]))
    check("supplement recovered on top of the feed", not h["short"]["degraded"]
          and h["short"]["count"] == 4, str(h["short"]))

    print("Google News down all morning: carry over and still flag")
    good = snap.read_text()
    s = FakeSession(); s.google = "down"
    items, h = run(s, snap)
    check("gnews-only carried over and degraded", h["gonly"]["degraded"]
          and h["gonly"]["carried"] == 3, str(h["gonly"]))
    check("carried items are flagged", all(it.get("carried_over") for it in items
                                           if it["source_id"] == "gonly"))
    check("degraded snapshot keeps yesterday's rows",
          len(json.loads(snap.read_text())["sources"]["gonly"]) == 3)

    print("Google News answers 200 with a web page")
    snap.write_text(good)
    s = FakeSession(); s.google = "html"
    items, h = run(s, snap)
    check("HTML 200 counts as a failure", h["gonly"]["degraded"]
          and "not a feed" in h["gonly"].get("reason", ""), str(h["gonly"]))

    print("Codex 1: the time budget is elapsed time")
    snap.write_text(good)
    s = FakeSession(); s.google = "down"
    t = time.monotonic()
    items, h = run(s, snap, started_ago=500, flip_after_first_pass="ok")
    check("no retry round once the deadline has passed", not h["gonly"]["retried"]
          and h["gonly"]["degraded"], str(h["gonly"]))

    print("Codex 2: a valid empty answer is not a failure, whatever the snapshot holds")
    snap.write_text(json.dumps({"sources": {"quiet": [{
        "url": "https://quiet.example/old", "title": "older story",
        "published_at": (NOW - timedelta(hours=20)).isoformat()}]}}))
    items, h = run(FakeSession(), snap)
    check("quiet source with in-window snapshot rows stays green",
          not h["quiet"]["degraded"] and h["quiet"]["carried"] == 0, str(h["quiet"]))

    print("Codex 3: a template section dropped since the snapshot stays out")
    tpl = src("tpl", method="rss", url="https://blocked.example/tpl",
              sections={"feed_template": "https://blocked.example/{section}",
                        "include": ["politics"]})
    rows = [{"url": f"https://tpl.example/{sec}/1", "title": f"{sec} story",
             "section": sec, "published_at": (NOW - timedelta(hours=3)).isoformat()}
            for sec in ("politics", "sport")]
    kept = fetch.finish(tpl, [{**r, "published_at": datetime.fromisoformat(r["published_at"])}
                              for r in rows], 48)
    check("only today's sections replay", [it["section"] for it in kept] == ["politics"],
          str([it["section"] for it in kept]))

    print("Codex 4: a damaged snapshot means no carry-over, not a crash")
    for bad in ("[]", '{"sources": {"t": 42}}', '{"sources": {"t": [1, {"url": 3}]}}', "{"):
        snap.write_text(bad)
        try:
            check(f"snapshot {bad[:24]!r}", intake.load_snapshot(snap) in ({}, {"t": []}))
        except Exception as exc:  # noqa: BLE001
            check(f"snapshot {bad[:24]!r}", False, repr(exc))

    print("Codex 5: resolved-URL dedupe keeps case-distinct paths")
    out, n = intake.dedupe_resolved([
        {"url": "https://Site.example/ArticleA"}, {"url": "https://site.example/articlea"},
        {"url": "https://www.site.example/ArticleA/", "carried_over": True},
    ])
    check("case-distinct paths both kept, carried copy dropped", n == 1
          and [it["url"] for it in out] == ["https://Site.example/ArticleA",
                                             "https://site.example/articlea"], str(out))
    out, n = intake.dedupe_resolved([
        {"url": "https://x.example/a", "carried_over": True}, {"url": "https://x.example/a"}])
    check("live copy wins over carried", n == 1 and not out[0].get("carried_over"))

    print("Codex 6.1: no request starts after HARD_STOP, even for a six-query source")
    clock = FakeClock(per_request=24)
    real_time = intake.time
    intake.time = clock
    fetch._clock = clock.monotonic
    intake.RETRY_AT, intake.DEADLINE, intake.HARD_STOP = [150.0, 330.0], 420.0, 510.0
    snap.write_text(good)
    many = [src("ina6", method="rss", url="https://blocked.example/ina",
                supplement_method="gnews",
                query=[f"site:ina{i}.example" for i in range(6)])]
    s = FakeSession(clock); s.google = "down"
    fetch._SESSION = s
    got = intake.first_pass(many, 48, lambda so, w: fetch.fetch_source(so, w))
    got.started = clock.t - 419           # recovery begins just before the deadline
    clock.hard_stop_at = got.started + intake.HARD_STOP
    items, health6 = intake.recover(got, 48, snap, lambda so, w: fetch.fetch_source(so, w))
    check("no Google request started after HARD_STOP", clock.late == 0,
          f"{clock.late} late requests, ended {clock.t - got.started:.0f}s after start")
    check("unasked queries keep the source degraded", health6[0]["degraded"], str(health6[0]))
    intake.time = real_time
    fetch._clock = time.monotonic
    intake.RETRY_AT, intake.DEADLINE, intake.HARD_STOP = [1.0, 2.0], 60.0, 90.0

    print("Codex 6.2: blocked feed + Google News answering empty is a quiet day")
    snap.write_text(good)
    s = FakeSession(); s.google = "empty"
    items, h = run(s, snap)
    check("ina_like stays green on a valid empty answer", not h["ina_like"]["degraded"],
          str(h["ina_like"]))

    print("Codex 6.3: a snapshot row with a wrong field type is skipped, not fatal")
    snap.write_text(json.dumps({"sources": {"gonly": [
        {"url": "https://x.example/a", "title": 42,
         "published_at": (NOW - timedelta(hours=3)).isoformat()},
        {"url": "https://x.example/b", "title": "fine",
         "published_at": (NOW - timedelta(hours=3)).isoformat()}]}}))
    s = FakeSession(); s.google = "down"
    try:
        items, h = run(s, snap)
        check("bad row skipped, good row carried", h["gonly"]["carried"] == 1, str(h["gonly"]))
    except Exception as exc:  # noqa: BLE001
        check("bad row skipped, good row carried", False, repr(exc))

    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
