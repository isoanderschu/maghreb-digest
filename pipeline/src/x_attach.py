"""Attach X posts to the stories they comment on.

The shape of this layer is a finding, not a preference. Measured over a real
week of the reader's own twelve accounts:

  - Volume is tiny and violently skewed. Morocco produced 227 posts in 7 days,
    of which ONE account (@Lahcenhaddad) wrote 161 and two accounts wrote 90%.
    All four Algerian accounts together produced 2 posts, both of which were a
    bare link with no text.
  - Nothing broke a story the news pipeline did not already have. Every post
    with substance was commentary on a story already in the digest.

So X is not a second newsroom. Posts attach to the story they comment on, and
the residue - relevant posts matching no story - goes in the X section.

NO CAPS (Tonio, 2026-09-26): every relevant post is shown, so the reader never
has to go to X. Until then per-author and per-story caps hid most of them
(26/09: 19 of 27 relevant posts hidden). What made showing everything
reasonable is upstream: replies to other people are dropped at fetch
(x_fetch.drop_replies - 46 of 91 raw posts on 24/09, all Haddad's), which
leaves ~13 posts a day. The web page groups them by person.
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
    "a border dispute, relations with a neighbour, the media), a country, a person or an "
    "institution is NOT enough."
)
ATTACH_QUESTION = "Is the post about the same specific news as Story {k}?"

# Posts judged this or worse never appear. `marginal` is kept out deliberately:
# on this corpus it is overwhelmingly self-promotion of the author's own column.
DROP_LEVELS = {"off_beat", "marginal"}


def _newest_first(post: dict):
    return post.get("published_at")


def _post_state(post: dict, heads: list[str], rules: str = ATTACH_RULES) -> str:
    lines = [
        rules,
        "",
        f"POST by {post.get('source_name') or '@' + str(post.get('handle'))}: "
        f"{post.get('gloss_en') or ''}",
        f"Original text: {(post.get('text') or '')[:2500]}",
    ]
    quoted = post.get("quoted") or {}
    if quoted.get("text"):
        lines.append(f"Quoting @{quoted.get('handle')}: {quoted['text'][:1000]}")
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
    E = jevmerge._embed([p["gloss_en"] + " " + (p.get("text") or "")[:1500] for p in live]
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

    # Newest first everywhere. Not by views: views favour old posts and big
    # accounts, and say nothing about substance.
    for rows in attached.values():
        rows.sort(key=_newest_first, reverse=True)
    residue = sorted((p for p in live if p["id"] not in claimed),
                     key=_newest_first, reverse=True)
    return attached, residue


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
        # Every part of a collapsed thread, readable in place. Other-language
        # copies are NOT published (Tonio, 2026-09-26): the preferred language
        # is enough, and the page does not mention the others. They stay in
        # the X trace for review.
        "parts": post.get("parts") or [],
        "variants": [],
        "quoted": post.get("quoted"),
        "reply_to": post.get("reply_to"),
    }
