#!/usr/bin/env python3
"""Cluster-quality audit for a built digest.

    python audit.py morocco

Reports the three failure modes that matter, so quality can be checked on any
future day instead of by eyeballing the site:

  1. MISSED MERGES  - pairs of different stories that look like the same event.
                      These are the "we missed a big thing" case: an event whose
                      coverage got split, so its attention mass is halved and it
                      ranks lower than it should.
  2. SUSPECT MERGES - clusters whose members look only loosely related. These
                      are worse than misses: a wrong merge invents a connection.
  3. WHAT GOT CUT   - what the filters removed, so nothing disappears silently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WEB_DATA = Path(__file__).parent.parent / "web" / "data"


def load(country: str) -> dict:
    path = WEB_DATA / f"{country}.json"
    if not path.exists():
        sys.exit(f"No digest at {path}. Run: python run.py {country}")
    return json.loads(path.read_text())


def story_text(story: dict) -> str:
    return " ".join(a["title"] or "" for a in story["articles"][:4])


def missed_merges(digest: dict, threshold: float = 0.30, top: int = 12) -> None:
    """Same-language story pairs that still look like one event."""
    stories = digest["stories"]
    by_lang: dict[str, list[int]] = {}
    for i, s in enumerate(stories):
        by_lang.setdefault(s["articles"][0]["lang"], []).append(i)

    print("\n=== 1. POSSIBLE MISSED MERGES (same language) ===")
    print("    High similarity but separate stories - attention mass is split.\n")
    found = 0
    for lang, idxs in by_lang.items():
        if len(idxs) < 2:
            continue
        texts = [story_text(stories[i]) for i in idxs]
        try:
            matrix = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
        except ValueError:
            continue
        sim = cosine_similarity(matrix)
        np.fill_diagonal(sim, 0)
        pairs = [
            (sim[a, b], idxs[a], idxs[b])
            for a in range(len(idxs))
            for b in range(a + 1, len(idxs))
            if sim[a, b] >= threshold
        ]
        for score, i, j in sorted(pairs, reverse=True)[:top]:
            found += 1
            oi = {a["source_name"] for a in stories[i]["articles"]}
            oj = {a["source_name"] for a in stories[j]["articles"]}
            same_outlet = " [SAME OUTLET - likely a series, not a miss]" if oi == oj else ""
            print(f"  {score:.2f} [{lang}]{same_outlet}")
            print(f"      A: {stories[i]['articles'][0]['title'][:74]}")
            print(f"      B: {stories[j]['articles'][0]['title'][:74]}")
    if not found:
        print("  none above threshold")


def suspect_merges(digest: dict, floor: float = 0.10) -> None:
    """Multi-article clusters whose members are only loosely related."""
    print("\n=== 2. SUSPECT MERGES (loose clusters) ===")
    print("    Members that barely resemble each other - a wrong merge invents")
    print("    a connection, which is worse than showing a story twice.\n")
    found = 0
    for s in digest["stories"]:
        arts = s["articles"]
        if len(arts) < 2:
            continue
        texts = [a["title"] or "" for a in arts]
        try:
            matrix = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
        except ValueError:
            continue
        sim = cosine_similarity(matrix)
        np.fill_diagonal(sim, 0)
        weakest = sim.max(axis=1).min()
        if weakest < floor:
            found += 1
            print(f"  weakest link {weakest:.2f}  ({len(arts)} articles)")
            for a in arts[:4]:
                print(f"      [{a['source_name'][:12]:12s}] {(a['title'] or '')[:64]}")
    if not found:
        print("  none below floor")


def what_got_cut(digest: dict) -> None:
    stats = digest.get("stats", {})
    print("\n=== 3. WHAT GOT CUT ===")
    print(f"  articles kept          {stats.get('articles', 0)}")
    print(f"  dropped on URL section {stats.get('dropped_gate0', 0)}")
    print(f"  dropped as non-article {stats.get('dropped_junk', 0)}  "
          f"{digest.get('junk_dropped', {})}")
    print(f"  corroboration-only     {stats.get('corroboration_only', 0)}"
          "  (in All headlines, out of the ranked view)")
    print(f"  labelled by LLM        {stats.get('labelled', 0)}"
          f"{'  <- no API key, so no topic filtering' if not stats.get('labelled') else ''}")

    langs: dict[str, int] = {}
    mixed = 0
    for s in digest["stories"]:
        ls = {a["lang"] for a in s["articles"]}
        if len(ls) > 1:
            mixed += 1
        for lang in ls:
            langs[lang] = langs.get(lang, 0) + 1
    print(f"  stories by language    {langs}")
    print(f"  cross-language stories {mixed}"
          f"{'  <- cross-lingual merge needs the API key' if mixed == 0 else ''}")


def main() -> None:
    country = sys.argv[1] if len(sys.argv) > 1 else "morocco"
    digest = load(country)
    print(f"AUDIT: {digest['display_name']} — {digest['digest_date']} "
          f"({digest['stats']['stories']} stories, "
          f"{digest['stats']['visible']} visible)")
    missed_merges(digest)
    suspect_merges(digest)
    what_got_cut(digest)


if __name__ == "__main__":
    main()
