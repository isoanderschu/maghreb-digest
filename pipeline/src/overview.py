"""The overview: what she reads first.

Two passes over the day's shortlist, both run once per country per run.

WHY THIS EXISTS. The beat level was doing two jobs and could only do one. Asked
"is this story central?" one story at a time, the labeller answered yes for 80 of
291 stories on a real Morocco day - and a level that a third of stories share
cannot order anything, so the top of the page fell through to outlet count. On
that same day 241 of 274 stories came from a single outlet, so outlet count was
nearly a constant too.

So `central` became a shortlist (see label.TRIAGE_TEMPLATE) and the ordering
moved here, where the question can be comparative: given everything that
happened today, what does she read first?

PASS 1 - THREADS. Twenty of those eighty stories were Ceuta. One running story
fragmented into twenty entries, several near-duplicates of each other. That is
not a same-event failure the merge judge should fix - these really are different
events - it is a missing relation: stories that belong to one continuing public
story. It has to be decided over the WHOLE pool at once, because thread identity
is relative to what else ran today. Deciding it inside triage cannot work:
triage sees independent batches of 30, runs them concurrently, and caches by
article URL, so the same story would get a different thread depending on which
batch it landed in and whether it was served from cache.

The model returns groups of ids and a display label. The label is never
identity - thread ids are assigned in code from the members - so there is no
slug to normalise and no drift to chase.

PASS 2 - RANK. The groups, not their members, are ranked comparatively, so a
twenty-item Ceuta thread competes for one slot rather than twenty. Each group
returns a lead and at most one secondary member for the overview.
"""
from __future__ import annotations

import llm

# One call per country per day decides the front page, so it is worth more than
# the model that bulk-labels 300 stories. Haiku 4.5 at ~2.5k in / 700 out is
# about $0.72/month for four countries, against $0.36 for the whole pipeline.
RANK_PREFER = ["anthropic"]
RANK_MODEL = "claude-haiku-4-5"

THREAD_SYSTEM = """You group today's news stories into running stories.

A RUNNING STORY is one continuing public story that the country is following \
over days: a crisis and its consequences, an election and its campaign, a \
scandal and the responses to it. Its parts are DIFFERENT events - a report, a \
denial, a protest, a court date - that a reader would think of as one story.

Group two stories together when a reader following the first would consider the \
second part of the same developing story. Do NOT group merely because they share \
a subject, a place or a topic: two unrelated crimes in the same city are not a \
running story, and neither are two economic statistics.

Most stories belong to no running story. Leave those alone as groups of one - \
that is the normal answer, not a failure.

Return every id exactly once, in exactly one group. For each group give a short \
label naming the running story in English (\"Ceuta migration crisis\", \"2026 \
legislative elections\"); for a group of one the label may be empty."""

THREAD_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["label", "ids"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["groups"],
    "additionalProperties": False,
}

RANK_SYSTEM = """You decide the running order of a daily news digest.

The reader is a political scientist in Germany who follows this country. She has \
fifteen minutes. Everything below already passed the editorial gate, so do not \
re-judge whether an item belongs - judge only what she should read FIRST.

Each entry is one story, sometimes with related updates listed under it. Rank \
the ENTRIES against each other on:
- consequence: what actually changes for the country because of this;
- whether she would be annoyed to have missed it;
- novelty: something that happened today beats another instalment of a story \
that has been running for days.

A story carried by several newsrooms has been judged important by several \
editors; a story carried by one may be an exclusive or may be filler - weigh it \
by what it says, not by the count alone.

Return the entries you would put on the page, best first, at most 20. For each, \
give the id, and for the top few a `why` of at most 12 words saying what earns \
the position. Where an entry has several members, name the one member you would \
show as `lead_id`, using that member's own `id`."""

RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "lead_id": {"type": "integer"},
                    "why": {"type": "string"},
                },
                "required": ["id", "lead_id", "why"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["order"],
    "additionalProperties": False,
}


def group_threads(cards: list[dict]) -> list[dict]:
    """Partition the pool into running stories.

    `cards` are {"id": int, "en": str, "titles": [str]}. Returns
    [{"label": str, "ids": [int]}] covering every id exactly once - coverage and
    uniqueness are enforced here rather than trusted, because a model that drops
    an id would silently drop a story off the page. Anything omitted, repeated or
    invented comes back as a group of one.
    """
    ids = [c["id"] for c in cards]
    if len(ids) < 2:
        return [{"label": "", "ids": ids}]

    data = llm.complete_json(
        system=THREAD_SYSTEM,
        payload=cards,
        schema=THREAD_SCHEMA,
        max_tokens=4000,
        tag="threads",
    )
    groups, seen = [], set()
    for g in (data or {}).get("groups", []):
        members = [i for i in g.get("ids", []) if i in set(ids) and i not in seen]
        if not members:
            continue
        seen.update(members)
        groups.append({"label": (g.get("label") or "").strip(), "ids": members})
    missing = [i for i in ids if i not in seen]
    if missing:
        print(f"       threads: {len(missing)} story/stories not placed; kept separate")
        groups.extend({"label": "", "ids": [i]} for i in missing)
    return groups


def rank_groups(entries: list[dict], limit: int = 20) -> list[dict]:
    """Order the running stories. Empty list on failure - the caller falls back.

    `entries` are {"id": int, "members": [{"id": int, "en":..., "outlets": int,
    "day_n": int}]}; a row's `lead_id` names one member id.
    """
    if not entries:
        return []
    data = llm.complete_json(
        system=RANK_SYSTEM,
        payload=entries,
        schema=RANK_SCHEMA,
        max_tokens=2000,
        tag="rank",
        prefer=RANK_PREFER,
        model=RANK_MODEL,
    )
    if not data:
        return []
    valid = {e["id"] for e in entries}
    out, seen = [], set()
    for row in data.get("order", []):
        i = row.get("id")
        if i in valid and i not in seen:
            seen.add(i)
            out.append(
                {
                    "id": i,
                    "lead_id": row.get("lead_id"),
                    "why": (row.get("why") or "").strip()[:80],
                }
            )
    return out[:limit]
