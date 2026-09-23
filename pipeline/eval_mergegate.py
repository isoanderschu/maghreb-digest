#!/usr/bin/env python3
"""Score every merge candidate with Jev and write a table sorted by score.

    python pipeline/eval_mergegate.py merge-trace-morocco.json --out-dir DIR

Input is the trace the pipeline writes with DIGEST_MERGE_TRACE (see
cluster.merge_by_english): every pair over the TF-IDF floor, not just the
capped 300, with both stories' evidence and whatever Qwen said about it.

Output:
  <DIR>/merge-jev-scores.json   the trace plus a `jev` probability per pair
  <DIR>/merge-jev-table.md      pairs sorted by Jev score, English headlines,
                                with Qwen's verdict alongside where it exists

Nothing here changes the pipeline. It exists so Tonio can read the sorted
list and choose the threshold below which pairs never reach Qwen.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import junkgate  # noqa: E402  (key lookup, endpoint and retry are shared)

QUESTION = {
    "same_event": {
        "type": "boolean",
        "instructions": "Do Story A and Story B report the same specific news event?",
        "criteria": {
            "true": (
                "Both report the same development: the same action, decision "
                "or incident, by the same actors, on the same occasion - even "
                "if worded differently or written in different languages."
            ),
            "false": (
                "They report different developments, even if they share a "
                "topic, a place, an institution or a person - for example two "
                "different election events, or an arrest and a later sentencing."
            ),
        },
    }
}


def _side(label: str, st: dict) -> str:
    lines = [f"{label}: {st.get('en') or ''}"]
    orig = [t for t in st.get("orig") or [] if t]
    if orig:
        lines.append("Original title(s): " + " | ".join(orig[:2]))
    text = (st.get("text") or "").strip()
    if text:
        lines.append("Excerpt: " + text[:200])
    return "\n".join(lines)


def state_for(a: dict, b: dict) -> str:
    return (
        "Two stories from Moroccan news outlets.\n\n"
        + _side("Story A", a) + "\n\n" + _side("Story B", b)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--workers", type=int, default=junkgate.WORKERS)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    key = junkgate._key()
    if not key:
        sys.exit("no AI_GATEWAY_API_KEY")
    trace = json.loads(args.trace.read_text())
    stories = {s["k"]: s for s in trace["stories"]}
    pairs = trace["pairs"][: args.limit] if args.limit else trace["pairs"]
    print(f"{len(pairs)} candidate pairs, {sum(p['judged'] for p in pairs)} of them "
          f"judged by Qwen in production")

    t0 = time.time()

    def go(p: dict) -> None:
        got = junkgate._evaluate(state_for(stories[p["a"]], stories[p["b"]]), QUESTION, key)
        p["jev"] = None if not got else got.get("same_event")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(go, pairs))
    print(f"{junkgate.stats()}  ({time.time() - t0:.0f}s wall)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored = dict(trace, pairs=pairs)
    (args.out_dir / "merge-jev-scores.json").write_text(
        json.dumps(scored, ensure_ascii=False, indent=1))

    ok = [p for p in pairs if p.get("jev") is not None]
    ok.sort(key=lambda p: -p["jev"])
    qwen = {"same": "✅ same", "different": "❌ different",
            "no_verdict": "– no verdict", "not_judged": ""}

    lines = [
        f"# Merge candidates sorted by Jev — {trace.get('country', '').title()}, "
        f"{trace.get('generated_at', '')[:10]}",
        "",
        f"**{len(ok)} candidate pairs** (every pair over the word-overlap floor). "
        f"Today Qwen judged only the {sum(p['judged'] for p in pairs)} with the most "
        f"word overlap.",
        "",
        "Jev = probability the two stories are the **same event**. TF-IDF = word-overlap "
        "score of the two English headlines, which is what decides today which pairs "
        "reach Qwen (only the top 300 by TF-IDF do). Qwen column = what Qwen said in "
        "production (empty = Qwen never saw the pair).",
        "",
        "## How many pairs would reach Qwen at each threshold",
        "",
        "| Threshold | Pairs sent to Qwen | Of Qwen's 'same' verdicts, kept |",
        "|---|---|---|",
    ]
    q_same = [p for p in ok if p["initial"] == "same"]
    for t in (0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02):
        n = sum(p["jev"] >= t for p in ok)
        k = sum(p["jev"] >= t for p in q_same)
        lines.append(f"| {t:.2f} | {n} | {k} of {len(q_same)} |")
    lines += [
        "",
        "## All pairs, highest Jev first",
        "",
        "| # | Jev | TF-IDF | Story A | Story B | TF-IDF rank | Qwen |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, p in enumerate(ok, 1):
        a, b = stories[p["a"]], stories[p["b"]]
        cell = lambda s: (s.get("en") or "").replace("|", "/")
        lines.append(
            f"| {i} | {p['jev']:.2f} | {p['tfidf']:.2f} | {cell(a)} | {cell(b)} | {p['rank']} | "
            f"{qwen.get(p['initial'], '')} |"
        )
    (args.out_dir / "merge-jev-table.md").write_text("\n".join(lines))
    failed = len(pairs) - len(ok)
    print(f"wrote {len(ok)} scored pairs{f', {failed} failed' if failed else ''} "
          f"-> {args.out_dir}")


if __name__ == "__main__":
    main()
