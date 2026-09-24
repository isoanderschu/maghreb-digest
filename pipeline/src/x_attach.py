"""Attach X posts to the stories they comment on.

The shape of this layer is a finding, not a preference. Measured over a real
week of the reader's own twelve accounts:

  - Volume is tiny and violently skewed. Morocco produced 227 posts in 7 days,
    of which ONE account (@Lahcenhaddad) wrote 161 and two accounts wrote 90%.
    All four Algerian accounts together produced 2 posts, both of which were a
    bare link with no text.
  - Nothing broke a story the news pipeline did not already have. Every post
    with substance was commentary on a story already in the digest.

So X is not a second newsroom and does not get a column of its own: a standalone
X panel would be empty for Algeria and a single MP's feed for Morocco. Posts
attach to the story they comment on, and the residue - relevant posts matching
no story - goes in a short section at the bottom of the page.

The per-author cap is the load-bearing part. Haddad wrote 15 posts in four days
about one Spanish talk show booking, each rephrased rather than repeated, with
pairwise text similarity of 0.19-0.51 - below any threshold that is safe for
deduplication. No similarity measure separates "said it again" from "said
something new" here, so the cap does it editorially instead: the reader gets
this person's position on a story, not their fifteen instalments of it.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import jevmerge
import junkgate
from cluster import is_live_blog

# WHICH STORY A POST COMMENTS ON: embeddings shortlist, Jev decides - the same
# design as story merging (jevmerge.py), for the same reason. Until 2026-09-24
# a word-overlap shortlist of 3 went to Qwen ("which one, or none"). On the
# 24/09 posts that was 9 right, 9 wrong, 2 loose out of 20 attachments, and the
# worst misses were the shortlist's fault: Haddad's "PAM wins with 97 seats"
# post was offered Bensaid's prediction and two regional results, never the
# PAM story itself. A one-sentence gloss and a news headline share too little
# vocabulary for word overlap.
#
# 1. Embed each post (English gloss + original text) and each story's English
#    headline (bge-m3, same as merging). Live blogs are never candidates.
#    The original text matters: the gloss alone ("Haddad summarizes the
#    election results") ranked the PAM-97-seats story 20th behind regional
#    results; with the text it ranks 1st. Right story in the top 10 for 8 of
#    the 9 must-attach posts (6 of 9 from the gloss alone).
# 2. The K nearest stories are the candidates.
# 3. One Jev call per post: the rule, the post (gloss + original text), the K
#    headlines, K independent yes/no questions.
# 4. The post attaches to its highest-scoring candidate if that clears
#    ATTACH_THRESHOLD; otherwise it goes to the residue ("other voices").
#
# Measured with eval_xattach.py on the 28 relevant posts of 24/09 (two runs,
# identical): at 0.8, 7 correct, 0 wrong, 3 must-attach posts left in the
# residue; at 0.6, 11 correct, 2 wrong. A wrong attachment puts a post under
# an unrelated story; a missed one still shows at the bottom - so 0.8. The
# earlier wording ("Does the post comment on Story k?") scored 4 correct and
# 2 wrong at 0.8.
ATTACH_K = int(os.getenv("DIGEST_X_ATTACH_K", "10"))
ATTACH_THRESHOLD = float(os.getenv("DIGEST_X_ATTACH_THRESHOLD", "0.80"))
ATTACH_RULES = (
    "A post COMMENTS ON a story when it is about the same specific event, decision, "
    "figure or statement that the story reports - reacting to it, disputing it, "
    "correcting it or adding to it. Sharing only a topic (the election in general, "
    "Western Sahara, relations with Spain, the media), a country, a person or an "
    "institution is NOT enough."
)
ATTACH_QUESTION = "Is the post about the same specific news as Story {k}?"

# What the reader sees, per story, per author and in the residue.
MAX_PER_AUTHOR_PER_STORY = 1
MAX_PER_AUTHOR_PER_DIGEST = 3
MAX_POSTS_PER_STORY = 4
MAX_RESIDUE_PER_AUTHOR = 2
MAX_RESIDUE = 12

# Posts judged this or worse never appear. `marginal` is kept out deliberately:
# on this corpus it is overwhelmingly self-promotion of the author's own column.
DROP_LEVELS = {"off_beat", "marginal"}

_RANK = {"central": 0, "relevant": 1, "marginal": 2, "off_beat": 3}


def _post_rank(post: dict) -> tuple[int, int]:
    """Best post first: relevance, then reach."""
    return (
        _RANK.get(post.get("beat_relevance"), 3),
        -int((post.get("engagement") or {}).get("views", 0)),
    )


def _post_state(post: dict, heads: list[str], rules: str = ATTACH_RULES) -> str:
    lines = [
        rules,
        "",
        f"POST by {post.get('source_name') or '@' + str(post.get('handle'))}: "
        f"{post.get('gloss_en') or ''}",
        f"Original text: {(post.get('text') or '')[:500]}",
    ]
    quoted = post.get("quoted") or {}
    if quoted.get("text"):
        lines.append(f"Quoting @{quoted.get('handle')}: {quoted['text'][:280]}")
    lines += [f"Story {c + 1}: {h}" for c, h in enumerate(heads)]
    return "\n".join(lines)


def score_posts(
    posts: list[dict], clusters: list[list[dict]], labels: list[dict]
) -> dict | None:
    """Jev scores of each post against its K nearest stories.

    Returns {"scores": {post_id: [[story_index, probability], ...]}, "stats"},
    or None if either API is unavailable - then nothing attaches and every
    relevant post goes to the residue.
    """
    live = [p for p in posts
            if p.get("beat_relevance") not in DROP_LEVELS and (p.get("gloss_en") or "").strip()]
    stories = [
        i for i, lab in enumerate(labels)
        if (lab.get("headline_en") or "").strip()
        and not any(is_live_blog(it) for it in clusters[i])
    ]
    if not live or not stories:
        return None
    key = junkgate._key()
    if not key:
        return None
    t0 = time.time()
    E = jevmerge._embed([p["gloss_en"] + " " + (p.get("text") or "")[:500] for p in live]
                        + [labels[i]["headline_en"] for i in stories])
    if E is None:
        return None
    sim = E[: len(live)] @ E[len(live):].T
    k = min(ATTACH_K, len(stories))
    before = dict(junkgate._stats)
    lock = threading.Lock()
    scores: dict[str, list[list]] = {}

    def ask(pi: int) -> None:
        cands = [stories[int(j)] for j in np.argsort(-sim[pi])[:k]]
        qs = {f"s{c + 1}": {"type": "boolean",
                            "instructions": ATTACH_QUESTION.format(k=c + 1)}
              for c in range(len(cands))}
        got = junkgate._evaluate(
            _post_state(live[pi], [labels[i]["headline_en"] for i in cands]), qs, key)
        if got is None:
            return            # unknown, not "no": the post simply stays unattached
        with lock:
            scores[live[pi]["id"]] = [[i, got.get(f"s{c + 1}")] for c, i in enumerate(cands)]

    with ThreadPoolExecutor(junkgate.WORKERS) as pool:
        list(pool.map(ask, range(len(live))))
    tokens = junkgate._stats["tokens"] - before["tokens"]
    return {
        "threshold": ATTACH_THRESHOLD,
        "scores": scores,
        "stats": {
            "posts": len(live),
            "calls": junkgate._stats["calls"] - before["calls"],
            "failed": junkgate._stats["errors"] - before["errors"],
            "cost_usd": round(tokens / 1e6 * 0.042, 5),
            "seconds": round(time.time() - t0, 1),
        },
    }


def attach_posts(
    posts: list[dict],
    labels: list[dict],
    scored: dict | None,
    threshold: float = ATTACH_THRESHOLD,
) -> tuple[dict[int, list[dict]], list[dict]]:
    """Map story index -> commentary rows, plus the unattached residue."""
    live = [p for p in posts if p.get("beat_relevance") not in DROP_LEVELS]
    if not live:
        return {}, []

    attached: dict[int, list[dict]] = {}
    claimed: set[str] = set()
    for post in live:
        cands = [(i, v) for i, v in ((scored or {}).get("scores") or {}).get(post["id"], [])
                 if v is not None]
        if not cands:
            continue
        best, prob = max(cands, key=lambda c: c[1])
        if prob >= threshold:
            attached.setdefault(best, []).append(post)
            claimed.add(post["id"])

    # ---- Cap 1: one voice per author per story, and a ceiling per story.
    for i, rows in attached.items():
        rows.sort(key=_post_rank)
        per_author: dict[str, int] = {}
        kept = []
        for p in rows:
            handle = p["handle"]
            if per_author.get(handle, 0) >= MAX_PER_AUTHOR_PER_STORY:
                continue
            per_author[handle] = per_author.get(handle, 0) + 1
            kept.append(p)
            if len(kept) >= MAX_POSTS_PER_STORY:
                break
        attached[i] = kept

    # ---- Cap 2: the same author across the WHOLE digest.
    #
    # A per-story cap alone does not stop one voice owning the page, and on real
    # data it did not: Haddad's Ceuta posts attached to five different Ceuta
    # stories, one row each, so he appeared five times over. He writes 71% of
    # this country's posts, so without this cap the X layer would simply be his
    # feed distributed across the digest.
    ranked = sorted(
        ((i, p) for i, rows in attached.items() for p in rows),
        key=lambda pair: _post_rank(pair[1]),
    )
    seen_per_author: dict[str, int] = {}
    keep: set[str] = set()
    for _, p in ranked:
        handle = p["handle"]
        if seen_per_author.get(handle, 0) >= MAX_PER_AUTHOR_PER_DIGEST:
            continue
        seen_per_author[handle] = seen_per_author.get(handle, 0) + 1
        keep.add(p["id"])
    for i in list(attached):
        rows = [p for p in attached[i] if p["id"] in keep]
        if rows:
            attached[i] = rows
        else:
            del attached[i]

    # ---- Residue: relevant posts that comment on nothing in today's news.
    residue = [p for p in live if p["id"] not in claimed]
    residue.sort(key=_post_rank)
    per_author = {}
    trimmed = []
    for p in residue:
        handle = p["handle"]
        if per_author.get(handle, 0) >= MAX_RESIDUE_PER_AUTHOR:
            continue
        per_author[handle] = per_author.get(handle, 0) + 1
        trimmed.append(p)
        if len(trimmed) >= MAX_RESIDUE:
            break

    # How much of each account was left out, so the UI can say "+12 more today"
    # rather than silently hiding it. Counted over everything that survived
    # relevance triage, which is what the reader would otherwise have seen.
    live_counts: dict[str, int] = {}
    for p in live:
        live_counts[p["handle"]] = live_counts.get(p["handle"], 0) + 1
    shown: dict[str, int] = {}
    for p in [q for rows in attached.values() for q in rows] + trimmed:
        shown[p["handle"]] = shown.get(p["handle"], 0) + 1
    for p in [q for rows in attached.values() for q in rows] + trimmed:
        p["also_posted"] = max(0, live_counts.get(p["handle"], 0) - shown.get(p["handle"], 0))

    return attached, trimmed


def render_post(post: dict) -> dict:
    """The frozen-JSON shape the web and email renderers read."""
    return {
        "id": post["id"],
        "handle": post["handle"],
        "author_name": post.get("source_name"),
        "alignment": post.get("alignment"),
        "gloss_en": post.get("gloss_en"),
        "text": post.get("text"),
        "lang": post.get("lang"),
        "url": post.get("url"),
        "published_at": (
            post["published_at"].isoformat() if post.get("published_at") else None
        ),
        "beat_relevance": post.get("beat_relevance"),
        "engagement": post.get("engagement"),
        "thread_parts": post.get("thread_parts", 1),
        # Translations of the same argument that were collapsed into this row.
        "variants": len(post.get("variants") or []),
        "also_posted": post.get("also_posted", 0),
        "quoted": post.get("quoted"),
        "reply_to": post.get("reply_to"),
    }
