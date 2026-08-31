#!/usr/bin/env python3
"""Sample stories from published snapshots into a set a human can label.

    python pipeline/build_labelset.py [--n 200]

Writes web/data/labelset.json, which the /label page walks through.

WHY SAMPLED, NOT RANDOM. 11,000 distinct stories sit in git history, and a
uniform sample of them would be mostly quiet chaff that the model and a human
would both wave through - lots of labels, almost no information. What is worth a
human's time is the DISAGREEMENT ZONE: the places the model's judgement is
actually load-bearing and could be wrong in either direction.

  - everything it called `central` (over-promotion is the loudest complaint)
  - `marginal` and `relevant` stories several outlets carried (under-promotion:
    corroborated stories the ranking is holding back)
  - a smaller slice of the quiet tail, as a control - if a human waves all of
    those through too, the sample was not actually adversarial

Each row carries the model's own verdict so agreement can be scored, but the
/label page never SHOWS it: seeing the machine's answer first is the fastest way
to get a rubber-stamped set that measures nothing.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
WEB_DATA = ROOT.parent / "web" / "data"
COUNTRIES = ("morocco", "algeria", "tunisia")


def _snapshots() -> list[tuple[str, dict]]:
    shas = subprocess.run(
        ["git", "log", "--format=%H", "--", "web/data"],
        capture_output=True, text=True, cwd=ROOT.parent,
    ).stdout.split()
    out = []
    for sha in shas:
        for country in COUNTRIES:
            r = subprocess.run(
                ["git", "show", f"{sha}:web/data/{country}.json"],
                capture_output=True, text=True, cwd=ROOT.parent,
            )
            if r.returncode:
                continue
            try:
                out.append((country, json.loads(r.stdout)))
            except json.JSONDecodeError:
                continue
    return out


def _outlets(story: dict) -> int:
    return len({a.get("newsroom") or a.get("source_name") for a in story["articles"]})


def collect() -> list[dict]:
    seen: set[tuple] = set()
    rows: list[dict] = []
    for country, digest in _snapshots():
        for s in digest.get("stories", []):
            head = (s.get("headline_en") or "").strip()
            if not head:
                continue
            key = (country, head.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "id": f"{country}:{s.get('id')}",
                "country": country,
                "date": (digest.get("digest_date") or "")[:10],
                "headline": head,
                "summary": s.get("summary_en") or "",
                "topic": s.get("topic"),
                "outlets": _outlets(s),
                "sources": [
                    {"name": a.get("source_name"), "title": (a.get("title") or "")[:150]}
                    for a in s["articles"][:4]
                ],
                # The model's own call. Kept for scoring, never shown while labelling.
                "model_beat": s.get("beat_relevance"),
            })
    return rows


def sample(rows: list[dict], n: int, seed: int = 20260831) -> list[dict]:
    rng = random.Random(seed)
    central = [r for r in rows if r["model_beat"] == "central"]
    corroborated = [
        r for r in rows
        if r["model_beat"] in ("relevant", "marginal") and r["outlets"] >= 2
    ]
    tail = [
        r for r in rows
        if r["model_beat"] in ("marginal", "off_beat") and r["outlets"] < 2
    ]
    for bucket in (central, corroborated, tail):
        rng.shuffle(bucket)
    want = [(central, 0.45), (corroborated, 0.35), (tail, 0.20)]
    picked: list[dict] = []
    for bucket, share in want:
        picked.extend(bucket[: int(n * share)])
    # Interleave countries and buckets so the labeller is not fed 90 Moroccan
    # `central` stories in a row, which invites pattern-answering.
    rng.shuffle(picked)
    return picked[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    rows = collect()
    picked = sample(rows, args.n)
    out = WEB_DATA / "labelset.json"
    out.write_text(json.dumps(picked, ensure_ascii=False, indent=1) + "\n")
    from collections import Counter
    print(f"{len(rows)} distinct stories -> sampled {len(picked)}")
    print("  by model verdict:", dict(Counter(r["model_beat"] for r in picked)))
    print("  by country:      ", dict(Counter(r["country"] for r in picked)))
    print(f"  wrote {out.relative_to(ROOT.parent)}")
