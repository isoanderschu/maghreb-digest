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

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# TF-IDF is a CANDIDATE GENERATOR here, not the decision. Measured against the
# real Morocco digest of 19 Aug, a one-sentence gloss and a news headline share
# so little vocabulary that the signal does not survive ranking:
#
#   0.145  Lmrabet on who caused the Ceuta rush  <-> "[Opinion] Ceuta: who had
#          an interest in making Morocco the culprit?"          (a true match)
#   0.161  Karam on a PM heckled over earthquake recovery <-> "Colombia
#          searching for survivors after earthquake"           (a false match)
#
# The false pair outscores the true one, so no threshold can separate them. What
# TF-IDF *does* do reliably is put the right story in the top few. So we take the
# top candidates and let the LLM judge them - the adjudication role the
# clustering literature reserves for it, exactly as merge_by_english does.
#
# ATTACH_AUTO is therefore a rare shortcut for overwhelming lexical overlap, not
# the mechanism; on real data it almost never fires.
ATTACH_AUTO = 0.45
ATTACH_FLOOR = 0.06
ATTACH_TOP_K = 3
ADJUDICATE_CAP = 150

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


def _story_text(label: dict) -> str:
    return f"{label.get('headline_en') or ''} {label.get('summary_en') or ''}".strip()


def attach_posts(
    posts: list[dict],
    labels: list[dict],
    adjudicate_fn=None,
) -> tuple[dict[int, list[dict]], list[dict]]:
    """Map story index -> commentary rows, plus the unattached residue.

    Matching happens entirely in English, for the same reason cross-language
    story merging does: a Spanish post and a cluster of Arabic articles share no
    surface vocabulary at all. The LLM gloss written in triage is the bridge.
    """
    live = [p for p in posts if p.get("beat_relevance") not in DROP_LEVELS]
    if not live:
        return {}, []

    glossed = [p for p in live if (p.get("gloss_en") or "").strip()]
    story_idx = [i for i, lab in enumerate(labels) if _story_text(lab)]

    attached: dict[int, list[dict]] = {}
    claimed: set[str] = set()

    if glossed and story_idx:
        texts = [_story_text(labels[i]) for i in story_idx] + [
            p["gloss_en"] for p in glossed
        ]
        try:
            matrix = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
        except ValueError:
            matrix = None

        if matrix is not None:
            n_stories = len(story_idx)
            sim = cosine_similarity(matrix[n_stories:], matrix[:n_stories])

            shortlists: list[tuple[int, list[int]]] = []
            for pi, post in enumerate(glossed):
                order = np.argsort(-sim[pi])[:ATTACH_TOP_K]
                best = int(order[0])
                if float(sim[pi, best]) >= ATTACH_AUTO:
                    attached.setdefault(story_idx[best], []).append(post)
                    claimed.add(post["id"])
                    continue
                shortlist = [int(si) for si in order if float(sim[pi, si]) >= ATTACH_FLOOR]
                if shortlist:
                    shortlists.append((pi, shortlist))

            if adjudicate_fn and shortlists:
                # One question per post - "which of these, or none" - rather
                # than one per pair. See label.choose_post_story for why.
                shortlists = shortlists[:ADJUDICATE_CAP]
                picks = adjudicate_fn(
                    [
                        (
                            {
                                "author": f"@{glossed[pi].get('handle')}",
                                "gloss_en": glossed[pi].get("gloss_en"),
                            },
                            [
                                {
                                    "headline_en": labels[story_idx[si]].get(
                                        "headline_en"
                                    ),
                                    "summary_en": labels[story_idx[si]].get(
                                        "summary_en"
                                    ),
                                }
                                for si in shortlist
                            ],
                        )
                        for pi, shortlist in shortlists
                    ]
                )
                for (pi, shortlist), pick in zip(shortlists, picks):
                    if pick is None:
                        continue
                    post = glossed[pi]
                    if post["id"] not in claimed:
                        attached.setdefault(story_idx[shortlist[pick]], []).append(post)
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
