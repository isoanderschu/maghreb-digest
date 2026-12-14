#!/usr/bin/env python3
"""Run the junk question bank over a real stage-5 intake and report.

    python pipeline/eval_junkgate.py morocco --out drops.json

Captures the articles exactly as they exist at stage 5 - after enrichment and
after every deterministic gate - then asks Jev the bank in
pipeline/config/junk_questions.yml and prints what each question would remove.

Nothing is removed and nothing is published. The point is a drop list a human
can judge: the unit here is the ARTICLE, and an article is not a story. A story
can survive while losing the member that carried the detail, or its only second
outlet, so judging this against the published story marks from August would
measure the wrong thing.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import jev  # noqa: E402
import junkgate  # noqa: E402
import run as pipeline  # noqa: E402
import stages  # noqa: E402
from enrich import enrich_all  # noqa: E402
from quality import partition  # noqa: E402

import fetch as fetch_mod  # noqa: E402


def capture(country: str, window: int) -> list[dict]:
    """Stage-5 articles: everything the deterministic pipeline keeps."""
    cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
    sources = [s for s in cfg["sources"] if s.get("active", True)]
    raw: list[dict] = []
    for src in sources:
        got = pipeline._safe_fetch(src, window)
        print(f"   {src['id']:14s} {len(got):4d}")
        raw.extend(got)
    kept, dropped = stages.gate_0(raw, cfg.get("exclude_url_patterns", []))
    kept, _ = partition(kept, pre_enrich=True)
    seen, items = set(), []
    for it in kept:
        if it["url_hash"] not in seen:
            seen.add(it["url_hash"])
            items.append(it)
    print(f"   gate 0 -> {len(items)}")
    items = enrich_all(items, deadline_seconds=300)
    items, late = stages.gate_0(items, cfg.get("exclude_url_patterns", []))
    # The same post-enrich section gate production runs (run.py), not a subset.
    items, _ = fetch_mod.late_section_gate(items, sources)
    print(f"   stage 5 -> {len(items)} articles")
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("country")
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--out", type=Path, default=Path("junk_drops.json"))
    ap.add_argument("--limit", type=int, default=0, help="first N articles only")
    ap.add_argument("--check-frozen", action="store_true",
                    help="only verify Morocco's rendered bank equals the frozen copy")
    args = ap.parse_args()

    if args.check_frozen:
        frozen = json.loads((ROOT / "fixtures" / "junk-bank-morocco.frozen.json").read_text())
        now = json.loads(json.dumps(junkgate.load_bank("morocco"), sort_keys=True))
        sys.exit(0 if now == frozen else "Morocco junk bank drifted from its frozen copy")

    key = jev.api_key()
    if not key:
        sys.exit("no AI_GATEWAY_API_KEY (env or repo-root .env)")
    bank = junkgate.load_bank(args.country)
    print(f"bank: {len(bank['questions'])} questions, "
          f"{sum(1 for q in bank['questions'] if q.get('unless'))} of them paired")

    items = capture(args.country, args.window)
    if args.limit:
        items = items[: args.limit]

    t0 = time.time()
    def judge(it):
        it["_junk"] = junkgate.judge(it, bank, key)
    with ThreadPoolExecutor(jev.WORKERS) as pool:
        list(pool.map(judge, items))
    print(f"\n{jev.summary()}  ({time.time() - t0:.0f}s wall)")

    rows = [
        {"url": it.get("url"), "source": it.get("source_name"),
         "lang": it.get("lang"), "section": it.get("section"),
         "title": it.get("title"), "summary": (it.get("summary") or "")[:200],
         **it["_junk"]}
        for it in items
    ]
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    hit = [r for r in rows if r["fired"]]
    print(f"\n{len(hit)} of {len(rows)} articles matched at least one question "
          f"({100 * len(hit) / max(len(rows), 1):.0f}%)\n")
    by_q = collections.Counter(q for r in hit for q in r["fired"])
    for q in bank["questions"]:
        n = by_q.get(q["id"], 0)
        print(f"  {q['id']:14s} {n:4d}  [{q['status']}]")

    for q in bank["questions"]:
        matched = [r for r in hit if q["id"] in r["fired"]]
        if not matched:
            continue
        print(f"\n=== {q['id']} ({len(matched)}) ===")
        for r in matched:
            p = r["probs"].get(q["id"])
            u = r["probs"].get(q["id"] + "__unless")
            extra = f" / rescue {u:.2f}" if u is not None else ""
            print(f"  [{p:.2f}{extra}] [{(r['source'] or '')[:12]:12s}] "
                  f"{(r['title'] or '')[:88]}")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
