"""Run the production overview pass on a frozen snapshot.

    python pipeline/eval_overview.py pipeline/fixtures/morocco-2026-09-15.json
    python pipeline/eval_overview.py <snapshot> --must-read A3,A17 --out report.json

Calls overview.build_order - the same function run.py calls - with the country's
current config, on the stories of a published digest. Triage, merging and
summaries are NOT rerun: the snapshot's labels are the input, which isolates
the overview from everything upstream.

`--must-read` takes story positions in the snapshot's `stories` list (A<n>, as
in .agent-bridge/threads/fix-overview/all-stories.md) and reports where each
one ended: on the page, ranked below it, dropped before the ranker, or never a
candidate at all (its triage level kept it out).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import run  # noqa: E402 - for the .env loader, so local keys match a real run
import llm  # noqa: E402
import label  # noqa: E402
import overview  # noqa: E402
import score  # noqa: E402


def apply_replay(stories: list[dict], replay: dict, name: str) -> None:
    """Relabel snapshot stories with replayed triage levels, the way run.py would.

    Salience is recomputed from the snapshot's own saved components with only
    the beat term swapped (label.beat_weight, score.WEIGHTS), and exclusion from
    label.is_excluded - so attention and recency stay as they were at the frozen
    timestamp and only the triage change moves anything. A story the replay
    failed to return keeps its snapshot label.
    """
    rows = replay.get("rows") or {k: ({"beat_relevance": v} if v else None)
                                  for k, v in replay.items()}
    changed = drift = 0
    for i, s in enumerate(stories):
        comps = dict(s.get("components") or {})
        before = sum(score.WEIGHTS[k] * comps.get(k, 0.0) for k in score.WEIGHTS)
        drift = max(drift, abs(before - (s.get("salience") or 0)))
        r = rows.get(f"A{i}")
        if not r:
            continue
        new = r.get("beat_relevance")
        changed += new != s.get("beat_relevance")
        weight = label.beat_weight({"beat_relevance": new})
        if weight is not None:
            comps["beat_affinity"] = weight
        s["beat_relevance"], s["labelled"] = new, True
        s["salience"] = sum(score.WEIGHTS[k] * comps.get(k, 0.0) for k in score.WEIGHTS)
        s["excluded"] = label.is_excluded({"beat_relevance": new}) or bool(
            s.get("corroboration_only"))
    # Rounding only; anything larger means score.WEIGHTS changed since the
    # snapshot was built and the recomputed order is not comparable.
    print(f"levels from {name}: {changed} story level(s) changed; "
          f"max salience reconstruction error {drift:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--must-read", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--levels", type=Path,
                    help="apply an eval_triage.py --out replay before ranking")
    ap.add_argument("--seed", type=int,
                    help="shuffle the order the ranker sees (position sensitivity)")
    ap.add_argument("--screen-model",
                    help="model for the format screen (sets DIGEST_SCREEN_MODEL)")
    ap.add_argument("--ballots", type=int,
                    help="ranking ballots combined by Borda (sets DIGEST_RANK_BALLOTS)")
    ap.add_argument("--rank-model",
                    help="provider:model for the ranker, e.g. deepinfra:Qwen/Qwen3-235B-A22B-Instruct-2507")
    ap.add_argument("--require-model", action="store_true",
                    help="exit non-zero if another provider answered the ranker")
    ap.add_argument("--screen-in", type=Path, help="reuse saved screen verdicts")
    ap.add_argument("--screen-out", type=Path, help="save this run's screen verdicts")
    args = ap.parse_args()
    import os
    if args.screen_model:
        os.environ["DIGEST_SCREEN_MODEL"] = args.screen_model
    if args.ballots:
        os.environ["DIGEST_RANK_BALLOTS"] = str(args.ballots)
    if args.rank_model:
        provider, _, model = args.rank_model.partition(":")
        os.environ["DIGEST_RANK_PROVIDER"], os.environ["DIGEST_RANK_MODEL"] = provider, model

    run._load_dotenv()
    if not llm.available():
        sys.exit(f"no provider with a key in chain {llm.chain()} - set DIGEST_LLM "
                 "(CI uses deepinfra,anthropic with DIGEST_LLM_MODEL=Qwen/Qwen3-32B)")
    print(f"llm: {llm.describe()}")

    digest = json.loads(args.snapshot.read_text())
    cfg = yaml.safe_load((ROOT / "config" / f"{digest['country']}.yml").read_text())
    stories = digest["stories"]
    if args.levels:
        apply_replay(stories, json.loads(args.levels.read_text()), args.levels.name)
    saved_screen = json.loads(args.screen_in.read_text()) if args.screen_in else None
    order, report = overview.build_order(stories, cfg, shuffle_seed=args.seed,
                                         screen=saved_screen)
    if args.screen_out:
        args.screen_out.write_text(json.dumps(report["screen"], ensure_ascii=False))
    print(f"rank config: {report['rank_config']}")
    answered = report["rank_config"].get("answered_by")
    if args.rank_model and answered and answered != args.rank_model:
        msg = (f"ranker fell back: asked {args.rank_model}, answered by {answered} - "
               "this arm does not measure the requested model")
        if args.require_model:
            sys.exit(msg)
        print(f"WARNING: {msg}")

    by_id = {s["id"]: s for s in stories}
    print(f"\ncentral {report['central']} | screened out {len(report['screened_out'])} | "
          f"unscreened (kept) {report['unscreened']} | candidates "
          f"{len(report['candidates'])} | not sent {len(report['omitted'])} | "
          f"shown {len(order)}")
    print("\nSCREENED OUT (review these - a must-read here is a screen failure)")
    for r in sorted(report["screened_out"], key=lambda r: r["format"]):
        print(f"  {r['format']:<25} {r['headline'][:78]}  <- \"{r['phrase'][:50]}\"")
    for o in report["omitted"]:
        print(f"  not sent ({o['reason']}): {by_id[o['id']]['headline_en'][:90]}")

    print("\nPAGE")
    sid_of = {c["id"]: c for c in report["candidates"]}
    for i, e in enumerate(order, 1):
        c = sid_of[e["lead_id"]]
        tag = f" [{'/'.join(c['caps'])}]" if c["caps"] else ""
        rel = "" if c["level"] == "central" else f" ({c['level']})"
        src = "" if e.get("source") == "ranked" else f" <{e.get('source')}>"
        print(f"  {i:2}. {c['headline'][:88]}{tag}{rel}{src}")
        if e["why"]:
            print(f"        why: {e['why']}")
    for n in report["notes"]:
        print(f"  note: {n}")

    # With an ensemble, show each constituent ballot's top 14 too (caps applied,
    # no backfill), so a single call is compared with its own aggregate rather
    # than with a single chosen after the fact.
    raw = report.get("rank_raw") or {}
    if raw.get("orders"):
        caps = overview.load_caps(cfg)
        limit = {c["name"]: c["max"] for c in caps}
        by_sid = {c["sid"]: by_id[c["id"]] for c in report["candidates"]}
        for k, ballot in enumerate(raw["orders"], 1):
            shown, page_ = {n: 0 for n in limit}, []
            for sid in ballot:
                s = by_sid[sid]
                names = overview.cap_hits(s, caps)
                if any(shown[n] >= limit[n] for n in names):
                    continue
                for n in names:
                    shown[n] += 1
                page_.append(s)
                if len(page_) >= 14:
                    break
            print(f"\nCONSTITUENT BALLOT {k} (seed {raw['seeds'][k - 1] if k <= len(raw['seeds']) else '?'})")
            for i, s in enumerate(page_, 1):
                print(f"  {i:2}. {s['headline_en'][:88]}")

    if args.must_read:
        page = {e["lead_id"] for e in order}
        cands = {c["id"] for c in report["candidates"]}
        omitted = {o["id"]: o["reason"] for o in report["omitted"]}
        screened = {r["id"]: r["format"] for r in report["screened_out"]}
        print("\nMUST-READ RETENTION")
        for tok in [t.strip() for t in args.must_read.split(",") if t.strip()]:
            s = stories[int(tok.lstrip("Aa"))]
            where = ("on page" if s["id"] in page
                     else "ranked below page" if s["id"] in cands
                     else f"SCREENED OUT ({screened[s['id']]})" if s["id"] in screened
                     else f"not sent ({omitted[s['id']]})" if s["id"] in omitted
                     else f"never a candidate (triage: {s.get('beat_relevance')})")
            print(f"  {tok:>5} {where:<34} {s['headline_en'][:70]}")

    if args.out:
        args.out.write_text(json.dumps({"order": order, **report},
                                       ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
