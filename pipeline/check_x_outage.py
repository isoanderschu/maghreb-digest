"""Offline checks for the X fetch (src/x_fetch.py, src/x_api.py) and its alert.

No network and no paid calls: urlopen is replaced by a fake provider and
time by a fake clock, so a simulated 20 s timeout costs nothing.
Run: python3 pipeline/check_x_outage.py

Replays the 21/11/2026 morning, when the provider timed out or answered 503
for every account and Iraq's 20 handles ran the build into its 25-minute
watchdog, and 20/12/2026, when it had closed for good (HTTP 410).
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
import x_api  # noqa: E402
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


PARAMS: dict = {}       # the query of the last timeline call


def post(handle: str, i: int) -> dict:
    """A post as the provider sends it."""
    when = (NOW - timedelta(hours=1, minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"id": f"{handle}-{i}", "text": f"A post by {handle} about the government, number {i}",
            "created_at": when, "lang": "en", "author": {}}


def page(posts: list[dict], cursor: str | None = None) -> dict:
    return {"data": posts, **({"next_cursor": cursor} if cursor else {})}


def run(behaviour, cached: list[dict] | None = None,
        info_cost: float = 0.2, accounts: list[dict] | None = None) -> tuple[list, dict, Clock, list]:
    """behaviour(handle, call_no) -> dict (JSON answer) or an exception to raise.

    Each call costs 1 s of fake time when answered, TIMEOUT when it times out.
    """
    clock = Clock()
    calls: list[str] = []
    counts: dict[str, int] = {}

    def urlopen(req, timeout):
        url = req.full_url
        if url == x_api.ME:
            calls.append("ME")
            if info_cost > timeout:     # the balance endpoint hangs
                clock.t += timeout
                raise TimeoutError("The read operation timed out")
            clock.t += info_cost
            return io.BytesIO(json.dumps({"balance": 70_000}).encode())
        parts = urllib.parse.urlparse(url)
        PARAMS.clear(); PARAMS.update(urllib.parse.parse_qs(parts.query))
        handle = parts.path.split("/")[-2]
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

    real = (x_api.urllib.request.urlopen, x_api.time.sleep, x_api.time.monotonic)
    x_api.urllib.request.urlopen = urlopen
    x_api.time.sleep, x_api.time.monotonic = clock.sleep, clock.monotonic
    x_fetch.LAST_RUN.clear()
    try:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x-posts.json"
            if cached:
                path.write_text(json.dumps(cached))
            posts = x_fetch.fetch_accounts(accounts or [{"handle": h} for h in HANDLES], 36,
                                           key="k", cache_path=path)
    finally:
        (x_api.urllib.request.urlopen, x_api.time.sleep, x_api.time.monotonic) = real
    return posts, dict(x_fetch.LAST_RUN), clock, calls


def http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, None)


FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)



# 1. 21/11 replay: every call times out.
cached = [{**x_fetch._normalise(x_api._raw(post("acct05", 0)), {"handle": "acct05"}),
           "published_at": (NOW - timedelta(hours=3)).isoformat()}]
posts, lr, clock, calls = run(lambda h, n: TimeoutError("The read operation timed out"), cached)
asked = [c for c in calls if c != "ME"]
check("timeouts: stops after 3 accounts", len(set(asked)) == 3, f"asked {sorted(set(asked))}")
check("timeouts: 2 attempts per account", len(asked) == 6, f"{len(asked)} calls")
check("timeouts: 17 accounts skipped, reason recorded",
      lr["skipped"] == 17 and "unreachable" in (lr["outage"] or ""), str(lr.get("outage")))
check("timeouts: cached posts still served", len(posts) == 1 and posts[0]["handle"] == "acct05")
check("timeouts: no closing balance call", calls.count("ME") == 0)
check("timeouts: well under the 25-min watchdog", clock.t < 180, f"{clock.t:.0f} s fake time")

# Before the change, for comparison: 5 attempts x 30 s per account, 20 accounts.
print(f"     (old code on the same outage: ~{20 * (5 * 30 + 4):,} s, watchdog {WATCHDOG:.0f} s)")

# 2. Every call answers 503.
posts, lr, clock, calls = run(lambda h, n: http(503))
asked = [c for c in calls if c != "ME"]
check("503: stops after 3 accounts, retried once each", len(asked) == 6 and lr["skipped"] == 17,
      f"{len(asked)} calls, {lr['skipped']} skipped")

# 3. Healthy service, one paginated account: everything fetched, nothing stopped.
def healthy(h, n):
    if h == "acct00" and n == 1:
        return page([post(h, i) for i in range(20)], "c")
    return page([post(h, 30 + n)])
posts, lr, clock, calls = run(healthy)
check("healthy: all 20 accounts asked, none skipped",
      len(set(c for c in calls if c != "ME")) == 20 and not lr["outage"] and lr["skipped"] == 0)
check("healthy: posts from every account", len({p["handle"] for p in posts}) == 20, f"{len(posts)} posts")
check("healthy: closing balance read", calls.count("ME") == 1)

# 4. 429 still gets its long backoff (the API working as designed, not an outage).
posts, lr, clock, calls = run(lambda h, n: http(429) if n <= 3 else page([]))
check("429: retried until it answers, no stop", lr["errors"] == 0 and not lr["outage"],
      f"{calls.count('acct00')} calls for acct00")

# 5. A 4xx for one bad handle is not an outage and does not stop the others.
posts, lr, clock, calls = run(lambda h, n: http(400) if h in ("acct01", "acct02", "acct03")
                              else page([]))
check("4xx: three bad handles in a row do not stop the fetch",
      not lr["outage"] and lr["errors"] == 3 and lr["skipped"] == 0)

# 6. A blip: one account times out, the rest answer - no stop.
posts, lr, clock, calls = run(lambda h, n: TimeoutError() if (h == "acct04" and n == 1)
                              else page([]))
check("blip: one timeout is retried and the account answers", lr["errors"] == 0 and not lr["outage"])

# 7. Half-working service: every other account times out, so the streak never
# reaches 3; the time budget has to end it.
posts, lr, clock, calls = run(lambda h, n: TimeoutError() if int(h[4:]) % 2
                              else page([]))
check("flaky: time budget stops the fetch", "budget" in (lr["outage"] or "") and lr["skipped"] > 0,
      f"{lr['outage']}, {lr['skipped']} skipped, {clock.t:.0f} s")
check("flaky: ends within budget + one account", clock.t <= x_api.X_BUDGET_S + 2 * x_api.TIMEOUT + 5)

# 7b. ONE account paginates
# slowly forever - each page times out once, then answers in 19 s with a next
# page. The budget must hold inside the account, not only between accounts.
def slow_pages(h, n):
    if h != "acct00":
        return page([])
    if n % 2:
        return TimeoutError("The read operation timed out")
    return (page([post(h, n)], f"c{n}"), 19.0)
# The page limit alone would end it sooner; raised here so the budget has to.
real_pages, x_api.MAX_PAGES = x_api.MAX_PAGES, 10
posts, lr, clock, calls = run(slow_pages)
check("slow pagination: budget enforced inside one account",
      clock.t <= x_api.X_BUDGET_S + 1 and "budget" in (lr["outage"] or ""),
      f"{clock.t:.0f} s fake time, {lr['outage']}, {lr['skipped']} without new posts")

# 7c. Same, on the LAST account: the stop is still recorded.
def slow_last(h, n):
    if h == HANDLES[-1]:
        return slow_pages("acct00", n)
    return page([])
posts, lr, clock, calls = run(slow_last)
x_api.MAX_PAGES = real_pages
check("slow pagination on the last account: still bounded and recorded",
      clock.t <= x_api.X_BUDGET_S + 1 and lr["outage"] and lr["skipped"] == 1,
      f"{clock.t:.0f} s, skipped {lr['skipped']}")

# 7d. Strictly consecutive: timeout, 400, timeout, 400, timeout is not an outage
# streak - the 400s are answers from a working service.
posts, lr, clock, calls = run(lambda h, n: (TimeoutError() if int(h[4:]) % 2 == 0 else http(400))
                              if int(h[4:]) < 5 else page([]))
check("interleaved 4xx resets the streak", not lr["outage"] and lr["errors"] == 5,
      f"{lr['errors']} errors, outage={lr['outage']}")

# 7e. The balance endpoint hangs, and 20 reads end 2 s before the budget. The
# closing balance call may wait only those 2 s.
posts, lr, clock, calls = run(lambda h, n: (page([]), 14.9),
                              info_cost=60.0)
check("closing balance call stays inside the budget",
      clock.t <= x_api.X_BUDGET_S + 0.5 and lr["skipped"] == 0
      and not lr["outage"] and calls.count("ME") == 1,
      f"{clock.t:.1f} s fake time")

# 7f. What the alert job makes of it. An X failure is emailed the same morning.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import notify_run  # noqa: E402


def assess(**x_by_country) -> tuple[list, list]:
    with tempfile.TemporaryDirectory() as d:
        for c, x in x_by_country.items():
            (Path(d) / f"run-summary-{c}.json").write_text(json.dumps(
                {"sources": [], "stats": {"visible": 14}, "jev": {}, "x": x}))
        problems, minor, _ = notify_run.assess(list(x_by_country), Path(d))
    return problems, minor


posts, lr, clock, calls = run(lambda h, n: TimeoutError("The read operation timed out"))
problems, minor = assess(iraq=lr, morocco=lr)
check("alert: X outage is one email problem for all countries",
      [p["kind"] for p in problems] == ["x"] and "Iraq" in problems[0]["what"]
      and "Morocco" in problems[0]["what"], problems[0]["what"] if problems else "")
check("alert: the email can be written", "X down" in notify_run.email(problems, minor, "u")[0])

# 7g. 20/12/2026 replay: the provider closed and answered 410 to everything,
# and nobody was told for a week.
posts, lr, clock, calls = run(lambda h, n: http(410), cached)
check("410: stops at the first account, cached posts served",
      len([c for c in calls if c != "ME"]) == 1 and lr["skipped"] == 20 and len(posts) == 1)
check("410: emailed", [p["kind"] for p in assess(iraq=lr)[0]] == ["x"], lr["outage"])
posts, lr, clock, calls = run(lambda h, n: http(401))
check("401: emailed", [p["kind"] for p in assess(iraq=lr)[0]] == ["x"], lr["outage"])

# 7h. No key: skipped, and emailed.
x_fetch.LAST_RUN.clear()
real_key, x_api.key = x_api.key, lambda: None
try:
    x_fetch.fetch_accounts([{"handle": "a"}], 36)
    check("no key: refuses to run", False)
except x_fetch.XConfigError:
    check("no key: emailed", [p["kind"] for p in assess(iraq=dict(x_fetch.LAST_RUN))[0]] == ["x"])
finally:
    x_api.key = real_key

# 7i. Half the accounts failing is an email; a few are a note.
def broken(k):
    return lambda h, n: http(404) if int(h[4:]) < k else page([post(h, 1)])
problems, minor = assess(iraq=run(broken(10))[1])
check("half the accounts failing: emailed", [p["kind"] for p in problems] == ["x"])
problems, minor = assess(iraq=run(broken(2))[1])
check("two accounts failing: a note, no email", not problems and len(minor) == 1, str(minor))

# 7j. Every answer empty: an email with Iraq's 20 accounts, not for a country
# with 5, where a day without posts is normal.
empty = run(lambda h, n: page([]))[1]
check("all accounts empty: emailed", [p["kind"] for p in assess(iraq=empty)[0]] == ["x"])
check("quiet small country: no email", not assess(algeria={**empty, "accounts": 5})[0])
check("healthy run: no email", not assess(iraq=run(healthy)[1])[0])

# 8. A connection refused (URLError) counts as an outage too.
posts, lr, clock, calls = run(lambda h, n: urllib.error.URLError("Connection refused"))
check("URLError: treated as an outage", lr["skipped"] == 17)

# 9. 402 still stops immediately via the old path.
posts, lr, clock, calls = run(lambda h, n: http(402))
check("402: credit stop unchanged", lr["credits_exhausted"] and len([c for c in calls if c != "ME"]) == 1)

# 10. The provider's format, field by field, through to a normalised post.
sample = {"id": "20", "text": "The minister of justice resigned this morning in Baghdad",
          "url": "https://x.com/a/status/20", "lang": "en",
          "created_at": "2026-12-26T06:00:00Z", "author": {"handle": "a", "avatar_url": "pic"},
          "conversation_id": "19", "is_reply": True, "in_reply_to_id": "19",
          "in_reply_to_handle": "a", "likes": 1, "retweets": 2, "replies": 3, "views": 4,
          "quoted_tweet": {"text": "quoted", "author": {"handle": "b"}}}
got = x_fetch._normalise(x_api._raw(sample), {"handle": "a"})
want = {"id": "20", "url": "https://x.com/a/status/20", "avatar_url": "pic", "lang": "en",
        "published_at": datetime(2026, 12, 26, 6, tzinfo=timezone.utc),
        "conversation_id": "19", "is_reply": True, "reply_to": "a", "reply_to_id": "19",
        "quoted": {"handle": "b", "text": "quoted"},
        "engagement": {"likes": 1, "reposts": 2, "replies": 3, "views": 4}}
wrong = {k: got[k] for k in want if got[k] != want[k]}
check("format: every field arrives", not wrong, str(wrong) if wrong else "")

# 10b. Spend is the posts bought; the balance survives one "too fast" refusal.
refused = []
real = (x_api.urllib.request.urlopen, x_api.time.sleep)
class _Me:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, *a): return b'{"balance": 931}'
def _open(req, timeout=None):
    refused.append(req.full_url)
    if len(refused) == 1:
        raise http(429)
    return _Me()
x_api.urllib.request.urlopen, x_api.time.sleep = _open, lambda s: None
try:
    check("balance: asked again after a 429", x_api.balance("k") == 931 and len(refused) == 2)
finally:
    x_api.urllib.request.urlopen, x_api.time.sleep = real
posts, lr, clock, calls = run(healthy)
check("spend is one credit per post bought", lr["credits_spent"] == lr["bought"] > 0)

# 11. Reposts are dropped, also when the original is missing.
posts, *_ = run(lambda h, n: page([{**post(h, 1), "is_retweet": True}, post(h, 2)]))
check("reposts dropped, own posts kept", len(posts) == 20)

# 12. Per-account options: the topic filter and skip_replies.
rows = [{**post("acct00", 1), "text": "Talks in Baghdad about the new budget law today"},
        {**post("acct00", 2), "text": "Elections in Ankara and the opposition candidates"},
        {**post("acct00", 3), "text": "Soranic manuscripts are on display at the museum"}]
posts, lr, clock, calls = run(lambda h, n: page(rows), accounts=[
    {"handle": "acct00", "topic_terms": ["Baghdad", "Soran"], "skip_replies": True}])
check("topic filter keeps whole-word matches only", [p["id"] for p in posts] == ["acct00-1"])
check("skip_replies is passed on", PARAMS["replies"] == ["false"])
run(lambda h, n: page([]))
since = int(PARAMS["since"][0])
check("asks only for the window, replies included",
      abs(since - (NOW - timedelta(hours=36)).timestamp()) < 120 and PARAMS["replies"] == ["true"])

print()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed")
sys.exit(1 if FAILS else 0)
