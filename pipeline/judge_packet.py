"""A blind judging packet for one day: what should she have seen?

    python pipeline/judge_packet.py <snapshot.json> --levels <replay.json> \
        --screen <screen.json> --out packet.md --key key.json [--tail 25 --seed 7]

Lists, in one shuffled table and with NO system verdicts: every central story
(screen survivors and screen rejects alike), every unlabelled story, and a
random sample of the remaining tail. A judge marks each row must-see / fine / no.
The key file maps row numbers to story ids and to which bucket each came from,
so page recall, screen false drops and triage misses can be scored afterwards
without the judge ever seeing which system chose what.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import eval_overview  # noqa: E402
import overview  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--levels", type=Path)
    ap.add_argument("--screen", type=Path)
    ap.add_argument("--tail", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    args = ap.parse_args()

    digest = json.loads(args.snapshot.read_text())
    stories = digest["stories"]
    if args.levels:
        eval_overview.apply_replay(stories, json.loads(args.levels.read_text()), args.levels.name)
    screen = json.loads(args.screen.read_text()) if args.screen else {}

    visible = [s for s in stories if not s.get("excluded")]
    central = [s for s in visible if s.get("beat_relevance") == "central"]
    unlabelled = [s for s in visible if not s.get("labelled") or not s.get("beat_relevance")]
    chosen = {s["id"] for s in central + unlabelled}
    rest = [s for s in stories if s["id"] not in chosen]
    rng = random.Random(args.seed)
    tail = rng.sample(rest, min(args.tail, len(rest)))

    def bucket(s: dict) -> str:
        if s in central:
            fmt = (screen.get(s["id"]) or {}).get("format")
            return f"central/screen:{fmt or 'none'}"
        if s in unlabelled:
            return "unlabelled"
        return f"tail/{s.get('beat_relevance')}"

    rows = central + unlabelled + tail
    rng.shuffle(rows)
    key = {}
    lines = [
        f"# What should she have seen? — {digest.get('display_name')} {digest.get('digest_date')}",
        "",
        "Mark each row: **M** = must see today · **F** = fine, but not top · **N** = no.",
        "Judge the headline as she would. No system verdicts are shown.",
        "",
        "| # | Mark | Headline (English) | Original title | Outlets |",
        "|---|---|---|---|---|",
    ]
    for n, s in enumerate(rows, 1):
        outlets = len({a.get("source_name") for a in s.get("articles") or []})
        title = overview._lead_title(s).replace("|", "/")[:110]
        head = (s.get("headline_en") or "").replace("|", "/")[:120]
        lines.append(f"| {n} |  | {head} | {title} | {outlets} |")
        key[str(n)] = {"id": s["id"], "bucket": bucket(s)}
    args.out.write_text("\n".join(lines) + "\n")
    args.key.write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"{len(rows)} rows ({len(central)} central, {len(unlabelled)} unlabelled, "
          f"{len(tail)} tail) -> {args.out}; key -> {args.key}")


if __name__ == "__main__":
    main()
