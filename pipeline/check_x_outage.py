"""Offline checks for the X fetch outage stop (src/x_fetch.py).

No network and no paid calls: urlopen is replaced by a fake twitterapi.io and
time by a fake clock, so a simulated 20 s timeout costs nothing.
Run: python3 pipeline/check_x_outage.py

Replays the 21/11/2026 morning, when twitterapi.io timed out or answered 503
for every account and Iraq's 20 handles ran the build into its 25-minute
watchdog.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import x_fetch  # noqa: E402

NOW = datetime.now(timezone.utc)
HANDLES = [f"acct{i:02d}" for i in range(20)]   # Iraq: 19 accounts + 1 news source
WATCHDOG = 1500.0


class Clock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, s):
        self.t += s

    def monotonic(self):
        return self.t


def tweet(handle: str, i: int) -> dict:
    when = (NOW - timedelta(hours=1, minutes=i)).strftime("%a %b %d %H:%M:%S %z %Y")
    return {"id": f"{handle}-{i}", "text": f"A post by {handle} about the government, number {i}",
            "createdAt": when, "lang": "en", "author": {}}


def run(behaviour, cached: list[dict] | None = None,
        info_cost: float = 0.2) -> tuple[list, dict, Clock, list]:
    """behaviour(handle, call_no) -> dict (JSON answer) or an exception to raise.

    Each call costs 1 s of fake time when answered, TIMEOUT when it times out.
    """
    clock = Clock()
    calls: list[str] = []
    counts: dict[str, int] = {}

    def urlopen(req, timeout):
        url = req.full_url
        if url == x_fetch.INFO:
            calls.append("INFO")
            if info_cost > timeout:     # the balance endpoint hangs
                clock.t += timeout
                raise TimeoutError("The read operation timed out")
            clock.t += info_cost
            return io.BytesIO(json.dumps({"recharge_credits": 700_000}).encode())
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["query"][0]
        handle = q.split()[0][5:]
        counts[handle] = counts.get(handle, 0) + 1
        calls.append(handle)
        out = behaviour(handle, counts[handle])
        if isinstance(out, BaseException):
            clock.t += timeout if isinstance(out, TimeoutError) else 1.0
            raise out
        cost = 1.0
        if isinstance(out, tuple):      # (answer, seconds the answer takes)
            out, cost = out
            if cost > timeout:          # the client gives up first
                clock.t += timeout
                raise TimeoutError("The read operation timed out")
        clock.t += cost
        return io.BytesIO(json.dumps(out).encode())

    real = (x_fetch.urllib.request.urlopen, x_fetch.time.sleep, x_fetch.time.monotonic)
    x_fetch.urllib.request.urlopen = urlopen
    x_fetch.time.sleep, x_fetch.time.monotonic = clock.sleep, clock.monotonic
    x_fetch.LAST_RUN.clear()
    try:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x-posts.json"
            if cached:
                path.write_text(json.dumps(cached))
            posts = x_fetch.fetch_accounts([{"handle": h} for h in HANDLES], 36,
                                           key="k", cache_path=path)
    finally:
        (x_fetch.urllib.request.urlopen, x_fetch.time.sleep, x_fetch.time.monotonic) = real
    return posts, dict(x_fetch.LAST_RUN), clock, calls


def http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, None)


FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)



# 1. 21/11 replay: every call times out.
cached = [{**x_fetch._normalise(tweet("acct05", 0), {"handle": "acct05"}),
           "published_at": (NOW - timedelta(hours=3)).isoformat()}]
posts, lr, clock, calls = run(lambda h, n: TimeoutError("The read operation timed out"), cached)
asked = [c for c in calls if c != "INFO"]
check("timeouts: stops after 3 accounts", len(set(asked)) == 3, f"asked {sorted(set(asked))}")
check("timeouts: 2 attempts per account", len(asked) == 6, f"{len(asked)} calls")
check("timeouts: 17 accounts skipped, reason recorded",
      lr["skipped"] == 17 and "unreachable" in (lr["outage"] or ""), str(lr.get("outage")))
check("timeouts: cached posts still served", len(posts) == 1 and posts[0]["handle"] == "acct05")
check("timeouts: no closing balance call", calls.count("INFO") == 1)
check("timeouts: well under the 25-min watchdog", clock.t < 180, f"{clock.t:.0f} s fake time")

# Before the change, for comparison: 5 attempts x 30 s per account, 20 accounts.
print(f"     (old code on the same outage: ~{20 * (5 * 30 + 4):,} s, watchdog {WATCHDOG:.0f} s)")

# 2. Every call answers 503.
posts, lr, clock, calls = run(lambda h, n: http(503))
asked = [c for c in calls if c != "INFO"]
check("503: stops after 3 accounts, retried once each", len(asked) == 6 and lr["skipped"] == 17,
      f"{len(asked)} calls, {lr['skipped']} skipped")

# 3. Healthy service, one paginated account: everything fetched, nothing stopped.
def healthy(h, n):
    if h == "acct00" and n == 1:
        return {"tweets": [tweet(h, i) for i in range(20)], "has_next_page": True,
                "next_cursor": "c"}
    return {"tweets": [tweet(h, 30 + n)], "has_next_page": False}
posts, lr, clock, calls = run(healthy)
check("healthy: all 20 accounts asked, none skipped",
      len(set(c for c in calls if c != "INFO")) == 20 and not lr["outage"] and lr["skipped"] == 0)
check("healthy: posts from every account", len({p["handle"] for p in posts}) == 20, f"{len(posts)} posts")
check("healthy: closing balance read", calls.count("INFO") == 2)

# 4. 429 still gets its long backoff (the API working as designed, not an outage).
posts, lr, clock, calls = run(lambda h, n: http(429) if n <= 3 else {"tweets": [], "has_next_page": False})
check("429: retried until it answers, no stop", lr["errors"] == 0 and not lr["outage"],
      f"{calls.count('acct00')} calls for acct00")

# 5. A 4xx for one bad handle is not an outage and does not stop the others.
posts, lr, clock, calls = run(lambda h, n: http(400) if h in ("acct01", "acct02", "acct03")
                              else {"tweets": [], "has_next_page": False})
check("4xx: three bad handles in a row do not stop the fetch",
      not lr["outage"] and lr["errors"] == 3 and lr["skipped"] == 0)

# 6. A blip: one account times out, the rest answer - no stop.
posts, lr, clock, calls = run(lambda h, n: TimeoutError() if (h == "acct04" and n == 1)
                              else {"tweets": [], "has_next_page": False})
check("blip: one timeout is retried and the account answers", lr["errors"] == 0 and not lr["outage"])

# 7. Half-working service: every other account times out, so the streak never
# reaches 3; the time budget has to end it.
posts, lr, clock, calls = run(lambda h, n: TimeoutError() if int(h[4:]) % 2
                              else {"tweets": [], "has_next_page": False})
check("flaky: time budget stops the fetch", "budget" in (lr["outage"] or "") and lr["skipped"] > 0,
      f"{lr['outage']}, {lr['skipped']} skipped, {clock.t:.0f} s")
check("flaky: ends within budget + one account", clock.t <= x_fetch.X_BUDGET_S + 2 * x_fetch.TIMEOUT + 5)

# 7b. Codex's case (bridge x-outage-stop, turn 002): ONE account paginates
# slowly forever - each page times out once, then answers in 19 s with a next
# page. The budget must hold inside the account, not only between accounts.
def slow_pages(h, n):
    if h != "acct00":
        return {"tweets": [], "has_next_page": False}
    if n % 2:
        return TimeoutError("The read operation timed out")
    return ({"tweets": [tweet(h, n)], "has_next_page": True, "next_cursor": f"c{n}"}, 19.0)
posts, lr, clock, calls = run(slow_pages)
check("slow pagination: budget enforced inside one account",
      clock.t <= x_fetch.X_BUDGET_S + 1 and "budget" in (lr["outage"] or ""),
      f"{clock.t:.0f} s fake time, {lr['outage']}, {lr['skipped']} without new posts")

# 7c. Same, on the LAST account: the stop is still recorded.
def slow_last(h, n):
    if h == HANDLES[-1]:
        return slow_pages("acct00", n)
    return {"tweets": [], "has_next_page": False}
posts, lr, clock, calls = run(slow_last)
check("slow pagination on the last account: still bounded and recorded",
      clock.t <= x_fetch.X_BUDGET_S + 1 and lr["outage"] and lr["skipped"] == 1,
      f"{clock.t:.0f} s, skipped {lr['skipped']}")

# 7d. Strictly consecutive: timeout, 400, timeout, 400, timeout is not an outage
# streak - the 400s are answers from a working service.
posts, lr, clock, calls = run(lambda h, n: (TimeoutError() if int(h[4:]) % 2 == 0 else http(400))
                              if int(h[4:]) < 5 else {"tweets": [], "has_next_page": False})
check("interleaved 4xx resets the streak", not lr["outage"] and lr["errors"] == 5,
      f"{lr['errors']} errors, outage={lr['outage']}")

# 7e. Codex turn 004: the balance endpoint hangs (opening call: 10 s cap),
# 20 searches of 14.4 s end at 298 s, 2 s before the budget. The closing
# balance call may wait only those 2 s.
posts, lr, clock, calls = run(lambda h, n: ({"tweets": [], "has_next_page": False}, 14.4),
                              info_cost=60.0)
check("closing balance call stays inside the budget",
      clock.t <= x_fetch.X_BUDGET_S + 0.5 and lr["skipped"] == 0
      and not lr["outage"] and calls.count("INFO") == 2,
      f"{clock.t:.1f} s fake time")

# 7f. The alert note counts failed and skipped accounts separately.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import notify_run  # noqa: E402
posts, lr, clock, calls = run(lambda h, n: TimeoutError("The read operation timed out"))
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "run-summary-iraq.json").write_text(json.dumps(
        {"sources": [], "stats": {"visible": 14}, "jev": {}, "x": lr}))
    problems, minor, _ = notify_run.assess(["iraq"], Path(d))
check("alert: X outage is a note, not an email problem", not problems and len(minor) == 1)
check("alert: note says 3 failed and 17 not fetched",
      "3 failed and 17" in (minor[0] if minor else ""), minor[0] if minor else "")

# 8. A connection refused (URLError) counts as an outage too.
posts, lr, clock, calls = run(lambda h, n: urllib.error.URLError("Connection refused"))
check("URLError: treated as an outage", lr["skipped"] == 17)

# 9. 402 still stops immediately via the old path.
posts, lr, clock, calls = run(lambda h, n: http(402))
check("402: credit stop unchanged", lr["credits_exhausted"] and len([c for c in calls if c != "INFO"]) == 1)

print()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
sys.exit(1 if FAILS else 0)
