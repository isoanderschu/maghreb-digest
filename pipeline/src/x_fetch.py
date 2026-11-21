"""X (Twitter) intake via twitterapi.io.

Route choice, measured 2026-08-18/19:

  - **nitter is gone.** Twelve public instances were probed; every one returned
    an empty body, a 502, or a Cloudflare/Anubis bot wall. It was never a
    production route (it violates X's ToS) and it is no longer even a recon one.
  - **Official X API**: pay-per-use is the only tier open to new developers
    since Feb 2026, at $0.005 per post read - roughly 33x this, for the same
    data.
  - **twitterapi.io**: $0.15 per 1,000 posts, no minimum. `advanced_search`
    takes `from:<handle> since_time:<unix>`, so each run pays only for posts it
    has not already seen.

Volume is small and extremely lumpy: measured over a week, three Moroccan
accounts produce ~20 posts/day between them while the other five manage under
one, and all four Algerian accounts together produce ~4-5 posts a WEEK. So this
is a commentary layer, not a second newsroom - see attach_posts() in x_attach.py.

Adapter contract mirrors fetch.py: normalised dicts with source_id, url, title,
published_at (tz-aware), lang.
"""
from __future__ import annotations

import html
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import fetch

API = "https://api.twitterapi.io/twitter/tweet/advanced_search"
# Balance, in credits (100,000 = $1; a post costs ~15). Free to read. Used only
# to PRINT spend per run - the one number that turns "why did we burn $0.10 in
# a day" from archaeology into a grep. The balance updates lazily, so per-run
# deltas are indicative rather than exact - which is fine for a smoke alarm.
# Pricing (twitterapi.io/pricing, checked 2026-11-21): every search call costs
# at least 15 credits, an EMPTY one too (on 2026-08-21 an empty search still
# measured 0); non-200 answers are not billed. A lagging balance can make a
# paid call look free.
INFO = "https://api.twitterapi.io/oapi/my/info"
LOW_CREDITS = 5_000     # ~$0.05 ~= 4 months of measured volume; warn below this
MAX_PAGES = 10          # 20 posts/page; 200 posts per account per run is ample
RATE_SLEEP = 1.2        # the API 429s readily; one call every ~1.2s is accepted

# Outage handling. On 21/11/2026 twitterapi.io timed out or answered 503 for
# the whole morning build. Each account then cost ~154 s (5 attempts x 30 s
# timeout), one account after another, and Iraq's 20 handles ran the build
# into its 25-minute watchdog before any story was made; the other countries
# lost 10-15 minutes each and published. A healthy search answers in 1-3 s
# (Iraq's 20 accounts took 70 s on 20/11), so:
#   - a call waits at most TIMEOUT and is tried OUTAGE_ATTEMPTS times when the
#     service is unreachable (timeout, connection error, 5xx); 429 keeps its
#     own longer backoff, since that is the API working as designed;
#   - OUTAGE_STREAK accounts in a row failing that way stop the X fetch for
#     the run, like an exhausted credit (402): the remaining accounts would
#     fail identically, and the cached posts still in the window are served;
#   - X_BUDGET_S caps the whole fetch, for a half-working service where
#     successes keep resetting the streak. It is checked before every request,
#     retry sleep and page (Codex, bridge thread x-outage-stop: a slow
#     paginated account otherwise ran 412 s on its own).
# Worst case is now ~2 minutes for an outage and X_BUDGET_S for anything else.
# The budget is BEST EFFORT: urllib's timeout bounds each blocking socket
# operation, not a whole response, so a server dripping a body slowly can
# still overrun it (Codex, turn 004). Nothing here can cancel that read; the
# 25-minute watchdog in run.py stays the backstop for it.
TIMEOUT = 20
CREDITS_TIMEOUT = 10    # the balance is bookkeeping; never wait long for it
OUTAGE_ATTEMPTS = 2
OUTAGE_STREAK = 3
X_BUDGET_S = 300

# Same-author duplicate collapsing - see collapse_duplicates.
NEAR_DUP = 0.55
# Translations: same author, different language, within 6 hours, AND the two
# texts embed as the same content (bge-m3, multilingual). Measured 2026-09-26
# on the 24/09 posts: a real EN/ES translation scored 0.89 (posted 2.5 h
# apart, so the old 45-minute window missed it); FR/ES/EN renderings of one
# sentence 0.91-0.94, Arabic 0.78; the 53 same-author different-language pairs
# the old timing-only rule merged were ALL different posts, scoring 0.36-0.71.
TRANSLATION_WINDOW_MIN = 360
TRANSLATION_SIM = 0.80
# Arabic scores lower against Latin-script copies: Lmrabet's FR/AR 3-part
# thread of 26/09 (posted 5 min apart) is a true translation at 0.73 overall.
# A second gate covers his habit - the same THREAD in several languages within
# minutes - by checking equivalence part by part rather than lowering the
# general bar: two threads with the same number of parts, posted within 15
# minutes, where every part matches its counterpart (>= 0.65) better than it
# matches any other part. Lmrabet: matching parts 0.71-0.77, mismatched at most
# 0.51. Single posts only merge at >= 0.80.
TRANSLATION_BURST_MIN = 15
TRANSLATION_PART_SIM = 0.65

# Which copy of a multilingual post to keep: English, then French, then
# Arabic, then Spanish (Tonio, 2026-09-26), then anything else (Catalan...).
# Only that copy is shown; the others are not displayed or mentioned.
LANG_PREFERENCE = ["en", "fr", "ar", "es"]


class XConfigError(RuntimeError):
    """Accounts are configured but no key is present - say so, do not guess."""


class XCreditExhausted(RuntimeError):
    """The API key is valid but out of credit (HTTP 402).

    Worth its own type because it is not a per-account failure: every remaining
    account will fail identically, so the run should stop asking rather than
    print the same error once per handle.
    """


class XBudgetExceeded(RuntimeError):
    """The X fetch used up X_BUDGET_S. Checked before every request, retry
    sleep and page, so one slow paginated account cannot overrun it."""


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


def _credits(key: str, deadline: float | None = None) -> int | None:
    """Current balance, or None - never let bookkeeping break the fetch.

    With a deadline it waits only for the time left, and not at all after it.
    """
    try:
        left = _remaining(deadline)
        req = urllib.request.Request(INFO, headers={"x-api-key": key})
        with urllib.request.urlopen(
                req, timeout=CREDITS_TIMEOUT if left is None
                else min(CREDITS_TIMEOUT, left)) as r:
            return int(json.load(r).get("recharge_credits"))
    except Exception:  # noqa: BLE001 - instrumentation only
        return None


def _key() -> str | None:
    return os.getenv("TWITTERAPI_IO_KEY") or None


def _clean(raw: str | None) -> str:
    """Unescape entities and collapse whitespace, keeping newlines as spaces.

    Same reasoning as fetch._clean: React escapes on output, so an entity left
    in the data reaches the reader as visible markup.
    """
    if not raw:
        return ""
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


def _parse_dt(value: str | None) -> datetime | None:
    """X stamps 'Wed Aug 19 08:14:51 +0000 2026', which is not RFC-822 order."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    except ValueError:
        return None


def _is_outage(exc: BaseException) -> bool:
    """The service is unreachable or broken, not this one request.

    Timeouts, refused or dropped connections, DNS failures and 5xx answers.
    HTTPError is a URLError subclass, so it is checked first: a 4xx (a bad
    handle or query) is about the request and must not count.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError,
                            http.client.HTTPException))


def _call(url: str, key: str, attempts: int = 5, deadline: float | None = None) -> dict:
    """One GET with exponential backoff on 429. The API rate-limits readily.

    An outage error (see _is_outage) is tried only OUTAGE_ATTEMPTS times.
    With a deadline, no request waits past it (XBudgetExceeded instead).
    """
    outages = 0
    for i in range(attempts):
        left = _remaining(deadline)
        req = urllib.request.Request(url, headers={"x-api-key": key})
        try:
            with urllib.request.urlopen(
                    req, timeout=TIMEOUT if left is None else min(TIMEOUT, left)) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 402:
                raise XCreditExhausted(
                    "twitterapi.io credit exhausted (HTTP 402) - top up at "
                    "twitterapi.io; the digest publishes without X until then"
                ) from exc
            if exc.code == 429 and i < attempts - 1:
                _pause(2**i, deadline)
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
            if _is_outage(exc):
                outages += 1
                if outages >= OUTAGE_ATTEMPTS:
                    raise
            if i == attempts - 1:
                raise
            _pause(1.0, deadline)
    return {}


def _search(query: str, key: str, deadline: float | None = None) -> list[dict]:
    tweets: list[dict] = []
    cursor = ""
    for _ in range(MAX_PAGES):
        params = {"query": query, "queryType": "Latest"}
        if cursor:
            params["cursor"] = cursor
        data = _call(f"{API}?{urllib.parse.urlencode(params)}", key, deadline=deadline)
        batch = data.get("tweets") or []
        tweets.extend(batch)
        if not data.get("has_next_page") or not batch:
            break
        cursor = data.get("next_cursor") or ""
        if not cursor:
            break
        _pause(RATE_SLEEP, deadline)
    return tweets


_URL_RE = re.compile(r"https?://\S+")
_MENTION_RE = re.compile(r"[@#]\w+")
# Below this many characters of actual prose, a post says nothing we can cluster,
# relevance-judge or show. Measured: both posts the four Algerian accounts
# produced in a week were a bare t.co link and nothing else (lang "zxx", the
# ISO code for "no linguistic content"), and Haddad's reply-chain posts are
# 30-mention headers with four words attached.
MIN_PROSE_CHARS = 25

# Version of the normalised post. 2 (2026-09-26): reply_to_id stored, quotes up
# to 1500 characters instead of 280.
SCHEMA = 2


def _prose(text: str) -> str:
    """What is left once links and @mention/#hashtag headers are removed."""
    return _MENTION_RE.sub(" ", _URL_RE.sub(" ", text)).strip()


def _normalise(raw: dict, account: dict) -> dict | None:
    published = _parse_dt(raw.get("createdAt"))
    text = _clean(raw.get("text"))
    if not published or not text:
        return None
    if len(_prose(text)) < MIN_PROSE_CHARS:
        return None

    quoted = raw.get("quoted_tweet") or None
    handle = account["handle"]
    return {
        "id": str(raw.get("id") or ""),
        "url": raw.get("twitterUrl") or raw.get("url") or "",
        "handle": handle,
        "source_id": f"x:{handle.lower()}",
        "source_name": account.get("name") or f"@{handle}",
        "alignment": account.get("alignment", "independent"),
        # The account's real avatar, straight off the author object we already
        # bought - stored locally at build (fetch_avatars.py) so the reader's
        # browser never announces itself to pbs.twimg.com, the same privacy line
        # the outlet logos hold.
        "avatar_url": (raw.get("author") or {}).get("profilePicture") or None,
        "text": text,
        # `title` so the post can flow through code written for articles.
        "title": text[:180],
        "published_at": published,
        "lang": (raw.get("lang") or "").lower() or "und",
        "conversation_id": str(raw.get("conversationId") or raw.get("id") or ""),
        "is_reply": bool(raw.get("isReply")),
        "reply_to": raw.get("inReplyToUsername"),
        "reply_to_id": str(raw.get("inReplyToId") or "") or None,
        "quoted": (
            {
                "handle": ((quoted.get("author") or {}).get("userName")),
                "text": _clean(quoted.get("text"))[:1500],
            }
            if quoted
            else None
        ),
        "engagement": {
            "likes": int(raw.get("likeCount") or 0),
            "reposts": int(raw.get("retweetCount") or 0),
            "replies": int(raw.get("replyCount") or 0),
            "views": int(raw.get("viewCount") or 0),
        },
        # Intake representation. Cached rows from an older one are re-bought
        # (see _load_cached), so a change here reaches posts already held.
        "schema": SCHEMA,
        # Filled in by collapse_duplicates.
        "thread_parts": 1,
        "variants": [],
    }


def _load_cached(path: Path | None, accounts: list[dict]) -> list[dict]:
    """Posts kept from previous runs, with account metadata refreshed.

    Alignment and display names live in the config and can change; the cached
    copy must not pin an old label onto a post.
    """
    if path is None:
        return []
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    by_handle = {a["handle"].lower(): a for a in accounts}
    out = []
    for row in rows:
        account = by_handle.get((row.get("handle") or "").lower())
        if not account:
            continue  # account removed from the config
        if row.get("schema", 1) < SCHEMA:
            continue  # older intake representation: buy it again (~$0.01 once)
        try:
            row["published_at"] = datetime.fromisoformat(row["published_at"])
        except (KeyError, TypeError, ValueError):
            continue
        row["alignment"] = account.get("alignment", "independent")
        row["source_name"] = account.get("name") or f"@{row['handle']}"
        out.append(row)
    return out


def _save_cached(path: Path | None, posts: list[dict]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                [
                    {**p, "published_at": p["published_at"].isoformat()}
                    for p in posts
                ],
                ensure_ascii=False,
            )
        )
    except OSError as exc:  # noqa: BLE001 - a cold cache costs money, not correctness
        print(f"       x: cache not written: {exc}")


# The last fetch_accounts call's bookkeeping, for the run summary (run.py):
# posts bought, credit balance before and after, accounts that errored, and
# whether the credits ran out mid-run.
LAST_RUN: dict = {}


def fetch_accounts(
    accounts: list[dict],
    window_hours: int,
    key: str | None = None,
    cache_path: Path | None = None,
) -> list[dict]:
    """Fetch recent posts for every active account.

    One query per handle rather than one OR'd query for all of them: `Latest`
    ordering interleaves accounts, so a loud account can push a quiet one off
    the end of the result set before pagination finishes. Twelve extra calls a
    day costs nothing and cannot silently lose an account.

    Posts are CACHED between runs, which fixes two things at once:

      - **The window is rebuilt, not re-fetched.** The digest covers 48h but
        runs daily, so without a cache every post is bought twice - once on the
        day it appears and again the next day. Asking only for what is newer
        than the newest post we already hold halves the bill.
      - **A failed fetch no longer empties the section.** The digest is a
        frozen snapshot rebuilt from scratch each run, so when the API returned
        402 the X layer silently vanished from a page that had shown it the day
        before. Posts already paid for are still in the window and are still
        shown; only genuinely new ones are missing.
    """
    key = key or _key()
    accounts = [a for a in accounts if a.get("active", True)]
    if not accounts:
        return []

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=window_hours)
    cached = [p for p in _load_cached(cache_path, accounts) if p["published_at"] >= cutoff]
    by_id = {p["id"]: p for p in cached}

    if not key:
        raise XConfigError(
            "x_accounts configured but TWITTERAPI_IO_KEY is unset; "
            "set it in .env locally or as a repo secret in CI"
        )

    # Outage stop (see OUTAGE_STREAK / X_BUDGET_S): why the fetch stopped
    # early, and how many accounts were left without new posts.
    outage, skipped, streak = None, 0, 0
    began = time.monotonic()
    deadline = began + X_BUDGET_S

    opening = _credits(key, deadline)
    bought = 0
    errors, stopped = 0, False

    for n, account in enumerate(accounts):
        handle = account["handle"]
        # Ask only for what we do not already hold. The overlap re-fetches a
        # little, deliberately: a post can be indexed slightly after the
        # timestamp it carries, and missing one is worse than paying for it.
        seen = [p["published_at"] for p in cached if p["handle"] == handle]
        start = max(cutoff, max(seen) - timedelta(minutes=30)) if seen else cutoff
        try:
            query = f"from:{handle} since_time:{int(start.timestamp())}"
            # `skip_replies`: an account whose output is mostly replies to
            # other people (Iraq's @Thaer350, ~70 a day), which drop_replies
            # would discard after we had paid for them. Costs the account's
            # self-reply thread parts, which such accounts rarely write.
            if account.get("skip_replies"):
                query += " -filter:replies"
            # `topic_terms`: buy only the posts that name the country. For a
            # prolific regional account (Iraq's @vvanwilgenburg: 84 posts in
            # 48 h, 54 judged off-topic - Iran, Syria, the UK) the search
            # itself filters, so the posts we would discard are never paid
            # for. Measured 29/09: 35 of 84 bought, every one about Iraq or
            # Kurdistan, 2 relevant posts missed.
            if account.get("topic_terms"):
                query += " (" + " OR ".join(
                    f'"{t}"' if " " in t else t for t in account["topic_terms"]) + ")"
            raw = _search(query, key, deadline)
        except XBudgetExceeded as exc:
            # This account's partial pages are dropped, not kept: keeping the
            # newest pages would move its since_time past the older posts we
            # never got, and the next run would not ask for them again.
            outage = str(exc)
            skipped = len(accounts) - n
            break
        except XCreditExhausted as exc:
            # Not per-account: every remaining handle fails the same way.
            print(f"       x: STOPPED - {exc}")
            print(f"       x: serving {len(by_id)} cached post(s) still in window")
            stopped = True
            break
        except Exception as exc:  # noqa: BLE001 - one bad account must not fail the run
            print(f"       x:{handle:18s} ERROR {type(exc).__name__}: {exc}")
            errors += 1
            # Strictly consecutive: any account that got an answer, even a
            # 4xx about its own query, shows the service is up.
            streak = streak + 1 if _is_outage(exc) else 0
            if streak >= OUTAGE_STREAK:
                outage = f"twitterapi.io unreachable for {streak} accounts in a row"
                skipped = len(accounts) - n - 1
                break
            continue

        streak = 0
        bought += len(raw)
        fresh = 0
        for row in raw:
            # A pure repost carries someone else's words; the account is the
            # filter here, so amplification without comment is not evidence of
            # what THIS voice is saying. Quote-posts are kept - they carry the
            # author's own line above the quoted material.
            if row.get("retweeted_tweet") and not account.get("include_reposts"):
                continue
            item = _normalise(row, account)
            if item and item["published_at"] >= cutoff:
                if item["id"] not in by_id:
                    fresh += 1
                by_id[item["id"]] = item
        held = sum(1 for p in by_id.values() if p["handle"] == handle)
        print(f"       x:{handle:18s} {held:4d} ({fresh} new)")

    if outage:
        print(f"       x: STOPPED - {outage}; {errors} account(s) failed, "
              f"{skipped} not asked or not completed")
        print(f"       x: serving {len(by_id)} cached post(s) still in window")

    out = sorted(by_id.values(), key=lambda p: p["published_at"], reverse=True)
    _save_cached(cache_path, out)

    # The spend line. `bought` is what this run PAID FOR (posts returned by the
    # API, ~15 credits each, before repost filtering); everything else in the
    # window came from cache. If bought regularly exceeds fresh by a wide
    # margin, the incremental since_time logic has regressed - that asymmetry
    # is the early-warning signal the 2026-08-19 build day lacked.
    # In an outage the balance call would only add one more timeout.
    closing = None if outage else _credits(key, deadline)
    LAST_RUN.update(accounts=len(accounts), bought=bought, errors=errors,
                    credits_exhausted=stopped, credits_before=opening,
                    credits_after=closing, posts_in_window=len(out),
                    outage=outage, skipped=skipped,
                    seconds=round(time.monotonic() - began, 1))
    spend = f", balance {closing:,}" if closing is not None else ""
    if opening is not None and closing is not None and opening > closing:
        spend += f" (-{opening - closing:,} this run)"
    print(f"       x: bought {bought} post(s) across "
          f"{len(accounts)} account(s){spend}")
    if closing is not None and closing < LOW_CREDITS:
        print(f"       x: WARNING balance below {LOW_CREDITS:,} credits - "
              "the X layer dies into 402 soon; top up at twitterapi.io")
    return out


def as_articles(posts: list[dict], source: dict) -> list[dict]:
    """Posts of an X account configured as a NEWS SOURCE, as article records.

    The same fields fetch.fetch_source stamps on an outlet's items, so the
    posts go through gate 0, the junk gate, clustering, triage and merging like
    any outlet's articles, and count as one outlet (`newsroom`). Deliberately
    NOT passed through collapse_duplicates: that joins every part of a
    conversation into one post, which is right for a commentator's thread and
    wrong for a wire posting successive updates on one event.

    Replies to other accounts are dropped (a news account's reply is a
    correction or a chat, not a news item); pure reposts were already dropped
    at fetch. The language is the post's own, not guessed from the script.
    """
    out = []
    for p in posts:
        if p.get("is_reply") and (p.get("reply_to") or "").lower() != p["handle"].lower():
            continue
        # The headline is the post minus its links (the ara.tv short link in
        # every Al Arabiya post). Hashtags stay: they are often the place name.
        title = re.sub(r"\s+", " ", _URL_RE.sub(" ", p["text"])).strip()
        if not title or not p.get("url"):
            continue
        out.append({
            "url": p["url"],
            "title": title,
            "summary": "",
            "published_at": p["published_at"],
            "image_url": None,
            "via_x": True,
            "source_id": source["id"],
            "source_name": source["name"],
            "newsroom": source.get("newsroom", source["id"]),
            "alignment": source.get("alignment", "independent"),
            "lang": p["lang"] if p["lang"] in ("ar", "en", "fr") else source.get("lang", "ar"),
            "url_hash": fetch.url_hash(p["url"]),
            "section": None,
            "corroboration_only": False,
            # Nothing to fetch: the post IS the article.
            "enrich_mode": "resolve_only",
            "browser": False,
        })
    return out


def _pick(group: list[dict]) -> dict:
    """The copy to keep from a set of same-author duplicates.

    Preferred language first, then engagement - a post that actually travelled
    is the one worth showing.
    """

    def rank(p: dict) -> tuple[int, int]:
        lang = p.get("lang") or "und"
        order = (
            LANG_PREFERENCE.index(lang)
            if lang in LANG_PREFERENCE
            else len(LANG_PREFERENCE)
        )
        return (order, -p["engagement"]["views"])

    return sorted(group, key=rank)[0]


def _merge_group(group: list[dict]) -> dict:
    """Collapse a duplicate set into its best member, keeping every other copy's
    text: the reader must be able to read each version without going to X."""
    if len(group) == 1:
        return group[0]
    keeper = dict(_pick(group))
    others = [p for p in group if p["id"] != keeper["id"]]
    keeper["variants"] = list(keeper.get("variants") or []) + [
        {"id": p["id"], "lang": p.get("lang"), "url": p.get("url"), "text": p["text"],
         "published_at": p["published_at"].isoformat(),
         # A translated thread keeps its own parts: id, link and time of each.
         "parts": p.get("parts") or []}
        for p in others
    ] + [v for p in others for v in (p.get("variants") or [])]
    # Engagement is summed across copies: four language versions of one argument
    # reached the sum of their audiences, and ranking should see that.
    for field in ("likes", "reposts", "replies", "views"):
        keeper["engagement"][field] = sum(p["engagement"][field] for p in group)
    return keeper


def _union(parent: dict[int, int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)


def _find(parent: dict[int, int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _order(p: dict) -> tuple:
    """Chronological order. Timestamps have one-second resolution and a thread
    is posted in a burst, so parts often share a second; X post ids are
    time-ordered and break the tie. (Haddad's 14-part thread rendered
    1,3,2,4,5,7,6,... on 26/09 because the sort was timestamp-only.)"""
    pid = str(p.get("id") or "")
    return (p["published_at"], int(pid) if pid.isdigit() else 0)


def _embed_texts(texts: list[str]):
    try:
        import jevmerge  # noqa: PLC0415 - bge-m3 via DeepInfra, shared with merging
        return jevmerge._embed(texts) if texts else None
    except Exception:  # noqa: BLE001
        return None


def _same_thread(a: dict, b: dict) -> bool:
    """Two threads that are translations of each other, part for part."""
    pa, pb = a.get("parts") or [], b.get("parts") or []
    if len(pa) < 2 or len(pa) != len(pb):
        return False
    vecs = _embed_texts([_prose(p["text"])[:2000] for p in pa + pb])
    if vecs is None:
        return False
    n = len(pa)
    sim = vecs[:n] @ vecs[n:].T
    return all(
        sim[k, k] >= TRANSLATION_PART_SIM and sim[k, k] == sim[k].max() == sim[:, k].max()
        for k in range(n)
    )


def drop_replies(posts: list[dict]) -> tuple[list[dict], int]:
    """Remove replies to other people; keep the author's own posts and threads.

    Tonio, 2026-09-26: in her X feed a reply from Haddad to some Spanish
    journalist does not appear unless she also follows that journalist; it lives
    on his profile's Replies tab. She cannot follow those exchanges, so neither
    does the digest. On 24/09 that was 46 of 91 raw posts, all Haddad's.

    Kept: posts that are not replies (including quote posts), and replies to
    HIMSELF that continue one of his own kept posts - a thread. Dropped: every
    reply to someone else, and a self-reply continuing such a reply.

    Decided post by post, not per conversation: Haddad posts a thread and then
    answers commenters underneath it, so the conversation holds both. (Thread
    collapsing used to fold those answers into the thread's text.)
    """
    ordered = sorted(posts, key=_order)
    own_roots = {p["id"] for p in ordered if not p.get("is_reply")}
    kept_ids: set[str] = set()
    kept = []
    for p in ordered:
        target = (p.get("reply_to") or "").lower()
        if not p.get("is_reply"):
            ok = True
        elif target and target != p["handle"].lower():
            ok = False
        elif p.get("reply_to_id"):
            # Replying to himself, or the API left the username out (it does
            # for some of Lmrabet's numbered thread parts): what decides is
            # whether the parent is one of his own kept posts.
            ok = p["reply_to_id"] in kept_ids
        elif target:
            # Self-reply without a parent id: a thread part when the
            # conversation starts with his own post.
            ok = p.get("conversation_id") in own_roots
        else:
            # No target and no parent id. Addressing someone ("@DesdelAtlantico
            # ...") is a reply to them; otherwise go by the conversation root.
            ok = (not (p.get("text") or "").startswith("@")
                  and p.get("conversation_id") in own_roots)
        if ok:
            kept_ids.add(p["id"])
            kept.append(p)
    return kept, len(posts) - len(kept)


def collapse_duplicates(
    posts: list[dict], trace: list | None = None
) -> tuple[list[dict], dict[str, int]]:
    """Three passes, run BEFORE anything is sent to an LLM (pass 2 embeds).

    Measured on a real week of these twelve accounts, this is not a marginal
    tidy-up - it is the difference between a usable layer and an unreadable one:

      1. **Threads.** A numbered argument arrives as N separate posts sharing a
         conversationId. One argument, one row.
      2. **Translations.** Lmrabet posts the same thread in Catalan, Spanish,
         Arabic and French within minutes. Different conversationIds, and Arabic
         shares no vocabulary with the Latin copies, so neither pass 1 nor pass 3
         catches it. Same author + different language + within 6 hours + the
         texts embed as the same content (>= TRANSLATION_SIM). Timing alone was
         the rule until 2026-09-26 and merged unrelated posts.
      3. **Near-duplicates.** Haddad posted four near-identical Spanish
         complaints about the same TV appearance inside eight minutes, each with
         its OWN conversationId - so thread collapsing alone would have shown all
         four. Character n-gram TF-IDF within an author catches these.

    Every merged copy keeps its text (`parts` for threads, `variants` for
    translations and near-duplicates). `trace`, if given, receives every
    translation candidate pair with its similarity.

    Returns the surviving posts and a per-pass count of what each removed.
    """
    if not posts:
        return [], {}

    posts = sorted(posts, key=_order)
    stats = {"threads": 0, "translations": 0, "near_duplicates": 0}

    # ---- 1. Threads: same author, same conversation.
    by_thread: dict[tuple[str, str], list[dict]] = {}
    for p in posts:
        by_thread.setdefault((p["handle"], p["conversation_id"]), []).append(p)
    threaded = []
    for group in by_thread.values():
        if len(group) > 1:
            stats["threads"] += len(group) - 1
            # Keep the opening post and note the length; the argument's first
            # move is what identifies it, and the rest is elaboration.
            head = dict(group[0])
            head["thread_parts"] = len(group)
            head["text"] = " ".join(p["text"] for p in group)
            head["title"] = head["text"][:180]
            head["parts"] = [
                {"id": p["id"], "url": p.get("url"), "text": p["text"],
                 "published_at": p["published_at"].isoformat()}
                for p in group
            ]
            for field in ("likes", "reposts", "replies", "views"):
                head["engagement"][field] = sum(p["engagement"][field] for p in group)
            threaded.append(head)
        else:
            threaded.append(group[0])

    # ---- 2. Translations: same author, different language, within hours, and
    # the texts actually say the same thing (multilingual embeddings). Without
    # an embedding key nothing merges here - a missed merge shows a post twice,
    # a wrong one silently destroys a post.
    vecs = _embed_texts([_prose(p["text"])[:2000] for p in threaded])
    index = {id(p): k for k, p in enumerate(threaded)}
    by_author: dict[str, list[dict]] = {}
    for p in threaded:
        by_author.setdefault(p["handle"], []).append(p)

    after_translation = []
    for group in by_author.values():
        group.sort(key=_order)
        parent = {i: i for i in range(len(group))}
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                gap = (
                    group[j]["published_at"] - group[i]["published_at"]
                ).total_seconds() / 60.0
                if gap > TRANSLATION_WINDOW_MIN:
                    break
                if group[i]["lang"] == group[j]["lang"] or vecs is None:
                    continue
                sim = float(vecs[index[id(group[i])]] @ vecs[index[id(group[j])]])
                same = sim >= TRANSLATION_SIM or (
                    gap <= TRANSLATION_BURST_MIN and _same_thread(group[i], group[j]))
                if trace is not None:
                    trace.append({"a": group[i]["id"], "b": group[j]["id"],
                                  "langs": [group[i]["lang"], group[j]["lang"]],
                                  "minutes": round(gap), "sim": round(sim, 3),
                                  "merged": same,
                                  "texts": [group[i]["text"][:300], group[j]["text"][:300]]})
                if same:
                    _union(parent, i, j)
        buckets: dict[int, list[dict]] = {}
        for i, p in enumerate(group):
            buckets.setdefault(_find(parent, i), []).append(p)
        for bucket in buckets.values():
            stats["translations"] += len(bucket) - 1
            after_translation.append(_merge_group(bucket))

    # ---- 3. Near-duplicates: same author, near-identical wording.
    by_author = {}
    for p in after_translation:
        by_author.setdefault(p["handle"], []).append(p)

    survivors = []
    for group in by_author.values():
        if len(group) < 2:
            survivors.extend(group)
            continue
        texts = [p["text"] for p in group]
        try:
            # Character n-grams, not words: these accounts rephrase rather than
            # copy, and char_wb also carries across the Romance languages they
            # post in.
            matrix = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1
            ).fit_transform(texts)
        except ValueError:
            survivors.extend(group)
            continue
        sim = cosine_similarity(matrix)
        np.fill_diagonal(sim, 0.0)
        parent = {i: i for i in range(len(group))}
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if sim[i, j] >= NEAR_DUP:
                    _union(parent, i, j)
        buckets = {}
        for i, p in enumerate(group):
            buckets.setdefault(_find(parent, i), []).append(p)
        for bucket in buckets.values():
            stats["near_duplicates"] += len(bucket) - 1
            survivors.append(_merge_group(bucket))

    survivors.sort(key=lambda p: p["published_at"], reverse=True)
    return survivors, stats
