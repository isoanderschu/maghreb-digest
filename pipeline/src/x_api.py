"""The X (Twitter) data provider: everything that knows WHO we buy posts from.

Changing provider means changing this file, the key's name in digest.yml and
README.md, and nothing else: `timeline` returns posts in the pipeline's own raw
shape (the one x_fetch._normalise reads), whatever the provider calls its fields.

Provider: xdataapi.io, since 2026-12-26. The previous one, twitterapi.io, shut
down for good on 2026-12-19 and answers HTTP 410 to everything. The official X
API costs about 40x as much. All cheap providers are unofficial and can vanish
the same way, which is why a dead one stops the fetch (XRefused) and emails the
maintainer the same morning (notify_run.py).

Posts are read from each account's TIMELINE, not from X's search: when
twitterapi.io closed, search broke at several providers for days while
timelines kept answering.

Billing: 1 credit per post returned, reposts included; failed calls and polls
with nothing new are free. The $10 pack is 80,000 credits.

Standard library only: weekly_report.py imports it without the pipeline's
dependencies.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

NAME = "xdataapi.io"
KEY_ENV = "XDATAAPI_KEY"
BASE = "https://api.xdataapi.io"
ME = f"{BASE}/v1/me"            # balance; free to read
CREDITS_PER_USD = 8_000
CREDITS_PER_POST = 1            # checked live 2026-12-26: 69 posts, 69 credits
LOW_CREDITS = 6_600             # ~3 weeks at ~310 posts a day
PAGE = 100                      # the endpoint's maximum
MAX_PAGES = 3                   # 300 new posts per account per run is ample
RATE_SLEEP = 1.2

# Outage handling. A provider has timed out or answered 503 for a whole
# morning build. With 5 attempts x 30 s timeout per account, one account after
# another, Iraq's 20 handles ran the build into its 25-minute watchdog before
# any story was made. So:
#   - a call waits at most TIMEOUT and is tried OUTAGE_ATTEMPTS times when the
#     service is unreachable (timeout, connection error, 5xx); 429 keeps its
#     own longer backoff, since that is the API working as designed;
#   - x_fetch stops after OUTAGE_STREAK accounts in a row failing that way, and
#     at once when the service refuses us outright (XRefused, XCreditExhausted);
#   - X_BUDGET_S caps the whole fetch, for a half-working service where
#     successes keep resetting the streak. It is checked before every request,
#     retry sleep and page.
# The budget is BEST EFFORT: urllib's timeout bounds each blocking socket
# operation, not a whole response, so a server dripping a body slowly can
# still overrun it. The 25-minute watchdog in run.py stays the backstop.
TIMEOUT = 20
CREDITS_TIMEOUT = 10    # the balance is bookkeeping; never wait long for it
OUTAGE_ATTEMPTS = 2
X_BUDGET_S = 300


class XCreditExhausted(RuntimeError):
    """The key is valid but out of credit (HTTP 402). Every remaining account
    would fail identically, so the run stops asking."""


class XRefused(RuntimeError):
    """The key is not accepted (401) or the service is closed (410). Like an
    empty balance, not about one account: stop asking."""


class XBudgetExceeded(RuntimeError):
    """The X fetch used up X_BUDGET_S."""


def key() -> str | None:
    return os.getenv(KEY_ENV) or None


def _remaining(deadline: float | None) -> float | None:
    """Seconds left before the deadline; raises once it has passed."""
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise XBudgetExceeded(f"X fetch over its {X_BUDGET_S}s budget")
    return left


def _pause(seconds: float, deadline: float | None) -> None:
    left = _remaining(deadline)
    if left is not None and seconds >= left:
        raise XBudgetExceeded(f"X fetch over its {X_BUDGET_S}s budget")
    time.sleep(seconds)


def is_outage(exc: BaseException) -> bool:
    """The service is unreachable or broken, not this one request.

    Timeouts, refused or dropped connections, DNS failures and 5xx answers.
    HTTPError is a URLError subclass, so it is checked first: a 4xx (a renamed
    or suspended account) is about the request and must not count.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError,
                            http.client.HTTPException))


def _retry_after(exc: urllib.error.HTTPError, default: float) -> float:
    try:
        return max(float(exc.headers.get("Retry-After")), default)
    except (AttributeError, TypeError, ValueError):
        return default


def get(url: str, api_key: str, attempts: int = 5, deadline: float | None = None) -> dict:
    """One GET, with backoff on 429 (the provider's Retry-After if longer).

    An outage error (see is_outage) is tried only OUTAGE_ATTEMPTS times.
    With a deadline, no request waits past it (XBudgetExceeded instead).
    """
    outages = 0
    for i in range(attempts):
        left = _remaining(deadline)
        req = urllib.request.Request(url, headers={"x-api-key": api_key})
        try:
            with urllib.request.urlopen(
                    req, timeout=TIMEOUT if left is None else min(TIMEOUT, left)) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 402:
                raise XCreditExhausted(f"{NAME} credit used up (HTTP 402)") from exc
            if exc.code == 401:
                raise XRefused(f"{NAME} does not accept the API key (HTTP 401)") from exc
            if exc.code == 410:
                raise XRefused(f"{NAME} says the service is closed (HTTP 410)") from exc
            if exc.code == 429 and i < attempts - 1:
                _pause(_retry_after(exc, 2**i), deadline)
                continue
            if exc.code >= 500:
                outages += 1
                if outages < OUTAGE_ATTEMPTS and i < attempts - 1:
                    _pause(2.0, deadline)
                    continue
            raise
        except Exception as exc:
            # A timeout cut short by the deadline is the budget, not an outage.
            _remaining(deadline)
            if is_outage(exc):
                outages += 1
                if outages >= OUTAGE_ATTEMPTS:
                    raise
            if i == attempts - 1:
                raise
            _pause(1.0, deadline)
    return {}


def balance(api_key: str, deadline: float | None = None) -> int | None:
    """Credits left, or None - never let bookkeeping break the fetch.

    With a deadline it waits only for the time left, and not at all after it.
    """
    for attempt in range(2):
        try:
            left = _remaining(deadline)
            req = urllib.request.Request(ME, headers={"x-api-key": api_key})
            with urllib.request.urlopen(
                    req, timeout=CREDITS_TIMEOUT if left is None
                    else min(CREDITS_TIMEOUT, left)) as r:
                return int(json.load(r)["balance"])
        except Exception as exc:  # noqa: BLE001 - instrumentation only
            # Refused for coming within a second of another call: once more.
            if attempt or getattr(exc, "code", None) != 429:
                return None
            wait = RATE_SLEEP
        try:
            _pause(wait, deadline)
        except XBudgetExceeded:
            return None
    return None


def avatar_url(handle: str, api_key: str) -> str | None:
    """The account's picture. Costs one credit."""
    return (get(f"{BASE}/v1/users/{handle}", api_key).get("data") or {}).get("avatar_url")


def _raw(t: dict) -> dict:
    """The provider's post in the pipeline's raw shape."""
    quoted = t.get("quoted_tweet")
    return {
        "id": t.get("id"),
        "url": t.get("url"),
        "text": t.get("text"),
        "createdAt": t.get("created_at"),
        "lang": t.get("lang"),
        "author": {"profilePicture": (t.get("author") or {}).get("avatar_url")},
        "conversationId": t.get("conversation_id"),
        "isReply": t.get("is_reply"),
        "inReplyToUsername": t.get("in_reply_to_handle"),
        "inReplyToId": t.get("in_reply_to_id"),
        "quoted_tweet": {"author": {"userName": (quoted.get("author") or {}).get("handle")},
                         "text": quoted.get("text")} if quoted else None,
        # The original may be missing (a protected account's post); the flag is not.
        "retweeted_tweet": t.get("retweeted_tweet") or t.get("is_retweet") or None,
        "likeCount": t.get("likes"),
        "retweetCount": t.get("retweets"),
        "replyCount": t.get("replies"),
        "viewCount": t.get("views"),
    }


def timeline(handle: str, since: datetime, api_key: str, replies: bool = True,
             deadline: float | None = None) -> list[dict]:
    """The account's posts newer than `since`, newest first, reposts included."""
    out: list[dict] = []
    params = {"count": PAGE, "since": int(since.timestamp()),
              "replies": "true" if replies else "false"}
    for page in range(MAX_PAGES):
        if page:
            _pause(RATE_SLEEP, deadline)
        data = get(f"{BASE}/v1/users/{handle}/tweets?{urllib.parse.urlencode(params)}",
                   api_key, deadline=deadline)
        out.extend(_raw(t) for t in data["data"])
        if not data.get("next_cursor"):
            break
        params["cursor"] = data["next_cursor"]
    return out
