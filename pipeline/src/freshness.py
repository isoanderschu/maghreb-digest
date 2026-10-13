"""Keep yesterday's news off the top of today's page.

Tonio's mother, 10/10: the page "often seems a day behind on the most
important news". She reads it at 08:00 and again during the morning. Measured
on the morning pages of 04-10 Oct (bridge thread freshness-day-behind): about
9 of the 14 top stories broke more than 24 h before the build, and ~4.6 of the
14 had already been in the previous day's top 14 - 2.9 of those with no new
article since. Together with a 36 h window (was 48; Tonio, 13/10), two hard
rules, decided by Tonio on 13/10, keep such stories below the fresh ones:

1. NOTHING NEW: a story that was in the previous edition's top 14 and has no
   article published since that edition was built. She has seen it.
2. TWO DAYS OLD, NOT BIG: a story whose coverage is mostly older than 24 h
   (median article age, so one preview article merged in does not make a
   fresh event "old") carried by fewer than OLD_MIN_OUTLETS newsrooms. On the
   week measured, most such stories on the page had a single outlet; the ones
   with 3+ were the big ones (the King's speech to parliament, 7; Algeria's
   2027 budget, 6; the Iraqi PM defending the devaluation, 6).

Demoted means "not a candidate for the ranker": the story stays in the digest
and in All headlines, and comes back onto the page only if too few fresh
stories are left to fill it (overview.build_order).

Per country, `freshness: {old_after_hours, old_min_outlets}` in its config.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path

OLD_AFTER_HOURS = 24
OLD_MIN_OUTLETS = 3
PAGE = 14


def _ts(v) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, str) and v:
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def outlets(story: dict) -> int:
    return len({a.get("newsroom") or a.get("source_name") for a in story.get("articles") or []})


def median_age_hours(story: dict, now: datetime) -> float | None:
    ages = [(now - t).total_seconds() / 3600 for a in story.get("articles") or []
            if (t := _ts(a.get("published_at")))]
    return statistics.median(ages) if ages else None


# ---- the previous edition ---------------------------------------------------
# "The previous edition" is the last page published on an EARLIER day. The
# checked-out web/data/<country>.json is usually yesterday's; on a rebuild day
# it is this morning's, so the build also keeps a small record per day in the
# cache (persisted between runs by the workflow) and picks the latest earlier
# one.

def _edition(digest: dict) -> dict | None:
    by = {s["id"]: s for s in digest.get("stories") or []}
    top = [by[o["lead_id"]] for o in (digest.get("overview_order") or [])[:PAGE]
           if o.get("lead_id") in by]
    if not digest.get("digest_date") or not digest.get("generated_at"):
        return None
    return {"digest_date": digest["digest_date"], "generated_at": digest["generated_at"],
            "top": [[a.get("url") for a in s.get("articles") or [] if a.get("url")]
                    for s in top]}


def previous_edition(published: Path, cache: Path, today: str) -> dict | None:
    """The latest edition from a day before `today`, or None. Never raises."""
    try:
        record = json.loads(cache.read_text())
        if not isinstance(record, dict):
            record = {}
    except (OSError, ValueError):
        record = {}
    try:
        current = _edition(json.loads(published.read_text()))
        if current:
            record[current["digest_date"]] = current
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    earlier = sorted(d for d in record if isinstance(d, str) and d < today)
    keep = {d: record[d] for d in sorted(record)[-4:]}
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(keep))
    except OSError:
        pass
    return record[earlier[-1]] if earlier else None


# ---- the rules ----------------------------------------------------------------

def demotions(candidates: list[dict], previous: dict | None, now: datetime,
              cfg: dict | None = None) -> dict[str, str]:
    """{story id: reason} for candidates that should not lead today's page."""
    spec = (cfg or {}).get("freshness") or {}
    old_after = float(spec.get("old_after_hours", OLD_AFTER_HOURS))
    min_outlets = int(spec.get("old_min_outlets", OLD_MIN_OUTLETS))
    prev_urls = [set(u) for u in (previous or {}).get("top") or []]
    prev_built = _ts((previous or {}).get("generated_at"))
    out: dict[str, str] = {}
    for s in candidates:
        urls = {a.get("url") for a in s.get("articles") or []}
        if prev_built and any(urls & p for p in prev_urls):
            newest = max((t for a in s.get("articles") or []
                          if (t := _ts(a.get("published_at")))), default=None)
            if newest is None or newest <= prev_built:
                out[s["id"]] = "on the previous page, nothing new since"
                continue
        age = median_age_hours(s, now)
        n = outlets(s)
        if age is not None and age > old_after and n < min_outlets:
            out[s["id"]] = f"mostly older than {old_after:.0f}h, {n} outlet{'s' if n != 1 else ''}"
    return out
