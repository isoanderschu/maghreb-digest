#!/usr/bin/env python3
"""Which story does an X post comment on? Benchmarks the Jev attach step.

    python pipeline/eval_xattach.py [variant ...]

Fixture: fixtures/xattach-2026-09-24.json - the 28 relevant Morocco posts of
24/09 (gloss, relevance, original text), the 204 published story headlines,
and per post the set of acceptable answers (story indices, "N" = none),
labelled by Claude reading every post and every headline. 9 posts must attach
(results, turnout, Sahara turnout, Ceuta crisis, EU "sanctions"); the rest
may or must stay unattached.

Each variant re-runs embeddings + one Jev call per post (~$0.001) and reports,
per cutoff: correct attachments, WRONG attachments (post under an unrelated
story - the error the reader sees), must-attach posts missed, correct nones.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import jevmerge, junkgate, x_attach  # noqa: E402

FIX = json.loads((ROOT / "fixtures" / "xattach-2026-09-24.json").read_text())
H = FIX["stories"]
LIVE = {66, 151}
POSTS = [p for p in FIX["posts"] if p["id"] in FIX["labels"]]
LAB = FIX["labels"]
STORIES = [i for i in range(len(H)) if i not in LIVE]

OLD_RULES = (
    "A post COMMENTS ON a news story when it reacts to, argues about, disputes, "
    "corrects or adds facts to the specific incident, decision, figure, statement or "
    "process that the story reports - including reactions to the story's own coverage "
    "of it. Sharing only a topic (the election in general, Western Sahara, relations "
    "with Spain, the media), a country, a person or an institution is NOT enough."
)
NEW_RULES = x_attach.ATTACH_RULES   # production
VARIANTS = {
    "gloss/old": ("gloss", OLD_RULES, "Does the post comment on Story {k}?"),
    "both/old": ("both", OLD_RULES, "Does the post comment on Story {k}?"),
    "both/new": ("both", NEW_RULES, x_attach.ATTACH_QUESTION),   # production
}


def run(name: str) -> dict:
    src, rules, q = VARIANTS[name]
    texts = [p["gloss_en"] if src == "gloss" else p["gloss_en"] + " " + p["text"][:500]
             for p in POSTS]
    E = jevmerge._embed(texts + [H[i] for i in STORIES])
    sim = E[: len(POSTS)] @ E[len(POSTS):].T
    key = junkgate._key()

    def ask(pi: int):
        cands = [STORIES[int(j)] for j in np.argsort(-sim[pi])[:10]]
        state = x_attach._post_state(POSTS[pi], [H[i] for i in cands], rules)
        qs = {f"s{c + 1}": {"type": "boolean", "instructions": q.format(k=c + 1)}
              for c in range(len(cands))}
        got = junkgate._evaluate(state, qs, key) or {}
        return POSTS[pi]["id"], [(i, got.get(f"s{c + 1}") or 0.0) for c, i in enumerate(cands)]

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(ask, range(len(POSTS))))


def report(name: str, scores: dict) -> None:
    must = sum("N" not in LAB[p["id"]] for p in POSTS)
    print(f"\n## {name}  ({len(POSTS)} posts, {must} must attach)\n")
    print("| Cutoff | Correct attach | Wrong attach | Must-attach missed | Correct none |")
    print("|---|---|---|---|---|")
    for t in (0.9, 0.8, 0.7, 0.6, 0.5):
        ok = wrong = missed = none_ok = 0
        for p in POSTS:
            best, v = max(scores[p["id"]], key=lambda c: c[1])
            acc = LAB[p["id"]]
            if v >= t:
                ok += best in acc
                wrong += best not in acc
            elif "N" in acc:
                none_ok += 1
            else:
                missed += 1
        print(f"| ≥{t:.1f} | {ok} | {wrong} | {missed} | {none_ok} |")


if __name__ == "__main__":
    for name in sys.argv[1:] or list(VARIANTS):
        report(name, run(name))
