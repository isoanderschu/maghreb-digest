#!/usr/bin/env python3
"""Score the current prompt against human labels.

    python pipeline/score_labels.py labels-2026-08-31.json
    python pipeline/score_labels.py labels.json --split          # hold out a test set

WHAT THIS IS FOR. Every relevance change until now has been argued from
spot-checks - I pick a few headlines, re-run them, and claim an improvement.
That is unfalsifiable and it is why the same complaints kept recurring. This
turns the question into a number that can go down as well as up.

HOW IT WORKS. The human labels are ground truth. The script re-runs the CURRENT
triage prompt over exactly the same stories and compares, reporting not just an
agreement rate but the shape of the disagreement: which direction it errs, and
on what kind of story. A single percentage hides the only thing worth knowing.

THE SPLIT MATTERS. Labelled examples have two uses that must not touch each
other: teaching the prompt (few-shot anchors) and measuring it. Choosing anchors
from the same stories you score on is marking your own homework - the model has
been shown the answer. `--split` reserves a `dev` third for choosing anchors and
scores only on the held-out `test` two-thirds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

# The labelling UI speaks the reader's language; the pipeline speaks its own.
HUMAN_TO_BEAT = {
    "must_show": "central",
    "useful": "relevant",
    "headlines_only": "marginal",
    "exclude": "off_beat",
}
ORDER = ["central", "relevant", "marginal", "off_beat"]
RANK = {level: i for i, level in enumerate(ORDER)}


def _load_dotenv() -> None:
    try:
        for line in (ROOT.parent / ".env").read_text().splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    except OSError:
        pass


def report(pairs: list[tuple[str, str, dict]], title: str) -> None:
    """pairs: (human_level, model_level, row)."""
    if not pairs:
        print(f"\n{title}: nothing to score")
        return
    n = len(pairs)
    exact = sum(1 for h, m, _ in pairs if h == m)
    adjacent = sum(1 for h, m, _ in pairs if abs(RANK[h] - RANK[m]) <= 1)
    over = sum(1 for h, m, _ in pairs if RANK[m] < RANK[h])   # model ranks it higher
    under = sum(1 for h, m, _ in pairs if RANK[m] > RANK[h])

    print(f"\n{'='*66}\n{title}  (n={n})\n{'='*66}")
    print(f"  exact agreement    {exact/n:6.1%}")
    print(f"  within one tier    {adjacent/n:6.1%}")
    print(f"  OVER-promoted      {over/n:6.1%}   ({over}) model says more important")
    print(f"  UNDER-promoted     {under/n:6.1%}   ({under}) model says less important")

    # GATE precision/recall - deliberately NOT called front-page precision.
    #
    # This measures the central+relevant gate, which is eligibility for the
    # overview, not the fourteen stories actually shown: Morocco can have 120
    # eligible stories and display 14 after topic weighting, corroboration and
    # MMR. Calling it "front-page precision" overstated what it measures.
    #
    # It is also computed on an ADVERSARIAL sample - inclusion depends on the old
    # model's own answer - so it is a regression signal, comparable between runs
    # of this script, and NOT an estimate of live quality. Reporting it as the
    # product metric would be wrong twice over.
    would_show = [(h, m, r) for h, m, r in pairs if m in ("central", "relevant")]
    if would_show:
        good = sum(1 for h, _, _ in would_show if h in ("central", "relevant"))
        print(f"\n  GATE PRECISION  {good/len(would_show):6.1%}"
              f"   ({good}/{len(would_show)} of what it lets through, you wanted)")
    wanted = [(h, m, r) for h, m, r in pairs if h in ("central", "relevant")]
    if wanted:
        found = sum(1 for _, m, _ in wanted if m in ("central", "relevant"))
        print(f"  GATE RECALL     {found/len(wanted):6.1%}"
              f"   ({found}/{len(wanted)} of what you wanted, it lets through)")
    print("  (gate = eligibility for the overview, not the 14 stories shown;"
          "\n   sample is adversarial, so this compares runs - it does not"
          " estimate live quality)")

    print("\n  confusion (rows = you, cols = model):")
    print("           " + "".join(f"{c[:8]:>10}" for c in ORDER))
    grid: dict[str, Counter] = defaultdict(Counter)
    for h, m, _ in pairs:
        grid[h][m] += 1
    for h in ORDER:
        print(f"  {h:8s} " + "".join(f"{grid[h][m]:>10d}" for m in ORDER))

    # Where it goes wrong, by topic - this is what turns a score into a fix.
    bad: dict[str, Counter] = defaultdict(Counter)
    for h, m, r in pairs:
        if h != m:
            bad[r.get("topic") or "unknown"][f"{h}->{m}"] += 1
    if bad:
        print("\n  biggest disagreements by topic:")
        ranked = sorted(bad.items(), key=lambda kv: -sum(kv[1].values()))
        for topic, c in ranked[:6]:
            detail = ", ".join(f"{k} x{v}" for k, v in c.most_common(3))
            print(f"    {topic[:34]:36s} {sum(c.values()):3d}   {detail}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", help="JSON from the /label tool")
    ap.add_argument("--on", default="val", choices=["dev", "val", "test", "all"],
                    help="which partition to score. dev=choose anchors here; "
                         "val=iterate here; test=lockbox, read ONCE at the end")
    ap.add_argument("--model", default=None, help="override DIGEST_LLM_MODEL")
    args = ap.parse_args()
    _load_dotenv()
    if args.model:
        os.environ["DIGEST_LLM_MODEL"] = args.model

    raw = json.loads(Path(args.labels).read_text())
    # The tool exports an envelope; a bare list is still accepted.
    exported = raw.get("labels", raw) if isinstance(raw, dict) else raw
    exported_version = raw.get("label_set_version") if isinstance(raw, dict) else None
    labels = {r["id"]: r for r in exported}

    doc = json.loads((ROOT.parent / "web" / "data" / "labelset.json").read_text())
    version, stories = doc["version"], doc["stories"]
    if exported_version and exported_version != version:
        sys.exit(
            f"these labels were made against label set {exported_version}, but "
            f"labelset.json is now {version}. Scoring them together would "
            "compare judgements about different stories."
        )
    labelset = {r["id"]: r for r in stories}
    rows = [labelset[i] | labels[i] for i in labels if i in labelset]
    if not rows:
        sys.exit("no overlap between the labels and labelset.json")

    # The partition is baked into the label set (hashed from the story id), so a
    # story's role never moves - scoring after 150 labels and again after 200
    # asks the same question of the same stories.
    if args.on != "all":
        rows = [r for r in rows if r.get("split") == args.on]
        print(f"scoring the '{args.on}' partition: {len(rows)} labelled stories")
        if args.on == "test":
            print("  NOTE: test is a lockbox. Reading it more than once while "
                  "developing turns it into a validation set.")

    import llm

    # Fail loudly rather than reporting "nothing to score". DEFAULT_CHAIN is
    # anthropic, so a laptop with only a DeepInfra key silently produced no
    # verdicts at all and the run looked like a scoring bug.
    if not llm.available():
        sys.exit(
            f"no LLM provider available (chain: {llm.describe()}).\n"
            "Set DIGEST_LLM to a provider you hold a key for, e.g.\n"
            "  DIGEST_LLM=deepinfra DIGEST_LLM_MODEL=Qwen/Qwen3-32B "
            "python pipeline/score_labels.py <labels.json>"
        )
    print(f"  scoring against: {llm.describe()}")

    import label as labeller

    by_country: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_country[r["country"]].append(r)

    pairs: list[tuple[str, str, dict]] = []
    for country, group in by_country.items():
        # Replay the payload production actually sends: up to two titles with
        # their REAL languages. Rebuilding this as one title tagged "fr" meant
        # Arabic stories were triaged as French and never received their
        # gazetteer hints, so a score could move because the input changed
        # rather than because the prompt did.
        clusters = [
            (
                [
                    {"title": t["title"], "lang": t.get("lang")}
                    for t in g.get("titles", [])
                    if t.get("title")
                ]
                or [{"title": g["headline"], "lang": None}]
            )
            for g in group
        ]
        print(f"  triaging {len(group)} {country} stories...", flush=True)
        out = labeller.triage_clusters(clusters, cache_path=None, country=country)
        for g, t in zip(group, out):
            human = HUMAN_TO_BEAT.get(g.get("human", ""))
            model = (t or {}).get("beat_relevance")
            if human and model:
                pairs.append((human, model, g))

    report(pairs, "CURRENT PROMPT vs YOUR LABELS")

    # The snapshot's own verdict, for free: how the labels compare to whatever
    # prompt was live when the story was published.
    past = [
        (HUMAN_TO_BEAT[g["human"]], g["model_beat"], g)
        for g in rows
        if g.get("model_beat") and HUMAN_TO_BEAT.get(g.get("human", ""))
    ]
    report(past, "AS PUBLISHED (the prompt that was live at the time)")


if __name__ == "__main__":
    main()
