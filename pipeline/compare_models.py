#!/usr/bin/env python3
"""Compare LLMs on the job this pipeline actually needs them for.

    python pipeline/compare_models.py \
        --models anthropic:claude-haiku-4-5 cerebras:qwen-3-32b cerebras:llama-3.3-70b

Reading the English headlines side by side tells you whether they *sound* right.
It does not tell you whether they WORK, and those are different questions.

The English headline is load-bearing: cross-language merging matches the Arabic
and the French cluster of one event on their translations. Degrade the Arabic
and the pairs stop matching - so the reader sees the same story twice, once in
each language, and the outlet counts that drive ranking are halved. That failure
is invisible in a side-by-side reading and obvious in a merge count.

So this measures the merge. Every story in a published digest that holds
articles in BOTH languages is a pair the live system already merged. Split those
back apart, re-translate with a candidate model, and see how many it puts back
together:

    recall       - known pairs the model re-merged. The number that matters.
    false merges - stories it joined that were never one story. Precision.

The ground truth is the live system's own output, so this is a FIDELITY test
against what you have today, not an absolute measure of correctness. A model
scoring 1.0 reproduces current behaviour; the question this answers is "can I
switch without losing anything", which is the actual decision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

WEB_DATA = ROOT.parent / "web" / "data"


def _load_dotenv() -> None:
    try:
        lines = (ROOT.parent / ".env").read_text().splitlines()
    except OSError:
        return
    for line in lines:
        if line.strip() and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def build_case(country: str) -> tuple[list[list[dict]], list[set[int]]]:
    """Per-language clusters, plus the groups that are known to be one story.

    A published story holding both Arabic and French articles was merged by the
    live system. Splitting it by language recreates the input the merger saw,
    and records which indices belong together.
    """
    digest = json.loads((WEB_DATA / f"{country}.json").read_text())
    clusters: list[list[dict]] = []
    truth: list[set[int]] = []

    for story in digest["stories"]:
        by_lang: dict[str, list[dict]] = {}
        for article in story["articles"]:
            by_lang.setdefault(article.get("lang") or "und", []).append(
                {"title": article.get("title"), "lang": article.get("lang")}
            )
        group = set()
        for items in by_lang.values():
            group.add(len(clusters))
            clusters.append(items)
        if len(group) > 1:
            truth.append(group)
    return clusters, truth


def score(clusters: list[list[dict]], labels: list[dict], truth: list[set[int]]) -> dict:
    """Re-run the real merger on these labels and compare against the truth."""
    from cluster import merge_by_english

    # No adjudicate_fn: this isolates what the TRANSLATION achieves. Adding the
    # LLM judge would measure the judge as well and blur the thing being tested.
    merged, _, count, _ = merge_by_english(clusters, list(labels), adjudicate_fn=None, auto_merge=True)

    # Which original indices ended up together. Cluster identity is lost in the
    # merge, so recover it by matching on the item objects themselves.
    index_of = {id(item): i for i, c in enumerate(clusters) for item in c}
    groups = [{index_of[id(it)] for it in c if id(it) in index_of} for c in merged]

    found = sum(1 for want in truth if any(want <= got for got in groups))
    false_merges = sum(
        1
        for got in groups
        if len(got) > 1 and not any(got <= want for want in truth)
    )
    labelled = sum(1 for lab in labels if lab.get("labelled"))
    return {
        "labelled": labelled,
        "of": len(clusters),
        "merges": count,
        "recall": found / len(truth) if truth else 0.0,
        "found": found,
        "pairs": len(truth),
        "false_merges": false_merges,
    }


def agreement(
    clusters: list[list[dict]],
    baseline: list[dict],
    candidate: list[dict],
    lang: str,
) -> dict:
    """How close a candidate's English lands to the baseline's, per language.

    The known-pair test above is honest but small - the newsroom dedup drops
    Arabic copies of same-newsroom French stories AFTER merging, so most of the
    evidence that a merge happened is gone from the published digest. On a real
    day that leaves 3-23 pairs per country, which is too few to separate models.

    This needs no ground truth and runs on every headline. It asks the question
    the merger actually asks: do these two English strings look alike to TF-IDF?
    If a candidate's translation of an Arabic headline lands in the same lexical
    neighbourhood as the baseline's, it will merge the same way. `same_bucket`
    uses merge_by_english's own auto-merge threshold, so it reads directly as
    "would this still have merged".
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    idx = [
        i for i, c in enumerate(clusters)
        if (c[0].get("lang") == lang)
        and baseline[i]["labelled"] and candidate[i]["labelled"]
    ]
    if not idx:
        return {"n": 0, "mean": 0.0, "same_bucket": 0.0}

    a = [baseline[i]["headline_en"] for i in idx]
    b = [candidate[i]["headline_en"] for i in idx]
    try:
        m = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(a + b)
    except ValueError:
        return {"n": len(idx), "mean": 0.0, "same_bucket": 0.0}
    sims = [float(cosine_similarity(m[i], m[len(idx) + i])[0][0]) for i in range(len(idx))]
    # 0.42 is merge_by_english's auto-merge threshold.
    return {
        "n": len(idx),
        "mean": sum(sims) / len(sims),
        "same_bucket": sum(1 for s in sims if s >= 0.42) / len(sims),
    }


def run_model(spec: str, clusters: list[list[dict]]) -> list[dict]:
    """Triage every cluster with one provider:model, bypassing the cache."""
    provider, _, model = spec.partition(":")
    os.environ["DIGEST_LLM"] = provider
    if model:
        os.environ["DIGEST_LLM_MODEL"] = model
    else:
        os.environ.pop("DIGEST_LLM_MODEL", None)

    for mod in ("llm", "label"):
        sys.modules.pop(mod, None)
    import label  # noqa: PLC0415 - re-imported so it picks up the new env

    triaged = label.triage_clusters(clusters, cache_path=None)
    return [
        {
            "headline_en": (t or {}).get("headline_en")
            or (c[0].get("title") or "").strip(),
            "summary_en": "",
            "beat_relevance": (t or {}).get("beat_relevance"),
            "labelled": bool(t),
        }
        for c, t in zip(clusters, triaged)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="provider:model, e.g. cerebras:qwen-3-32b")
    ap.add_argument("--countries", nargs="+",
                    default=["morocco", "algeria", "tunisia"])
    ap.add_argument("--samples", type=int, default=6,
                    help="Arabic headlines to print side by side")
    args = ap.parse_args()
    _load_dotenv()

    results: dict[str, dict[str, dict]] = {}
    headlines: dict[str, dict[int, str]] = {}
    cases: dict[str, tuple] = {}
    sample_of: str | None = None

    for country in args.countries:
        if not (WEB_DATA / f"{country}.json").exists():
            print(f"skipping {country}: no digest built")
            continue
        clusters, truth = build_case(country)
        cases[country] = (clusters, truth)
        print(f"\n=== {country}: {len(clusters)} single-language clusters, "
              f"{len(truth)} known cross-language pairs")

        baseline_labels = None
        for spec in args.models:
            labels = run_model(spec, clusters)
            stats = score(clusters, labels, truth)
            # The FIRST model listed is the baseline everything else is compared
            # against - put the one you currently run there.
            if baseline_labels is None:
                baseline_labels = labels
            for lang in ("ar", "fr"):
                stats[lang] = agreement(clusters, baseline_labels, labels, lang)
            results.setdefault(spec, {})[country] = stats
            print(
                f"    {spec:34s} labelled {stats['labelled']:3d}/{stats['of']:3d}  "
                f"recall {stats['recall']:.0%} ({stats['found']}/{stats['pairs']})  "
                f"AR agree {stats['ar']['same_bucket']:.0%}  "
                f"FR agree {stats['fr']['same_bucket']:.0%}"
            )
            if sample_of is None:
                sample_of = country
            if country == sample_of:
                arabic = [
                    i for i, c in enumerate(clusters)
                    if c[0].get("lang") == "ar" and labels[i]["labelled"]
                ][: args.samples]
                headlines.setdefault(spec, {}).update(
                    {i: labels[i]["headline_en"] for i in arabic}
                )

        # Report after EVERY country, not once at the end. Two bake-offs were
        # killed by the workflow timeout mid-run (2026-08-20, at 30 and then at
        # 60 minutes) and both lost every table, because the summary printed
        # only after the last model of the last country. The per-model progress
        # lines had streamed and survived; the tables had not. Reporting per
        # country makes a timeout cost the unfinished country, not the run.
        report(results, cases, headlines, sample_of)

    print("\n\nFINAL")
    report(results, cases, headlines, sample_of)


def report(
    results: dict[str, dict[str, dict]],
    cases: dict[str, tuple],
    headlines: dict[str, dict[int, str]],
    sample_of: str | None,
) -> None:
    """Print every table from the results gathered so far."""
    print("\n\n=== AGREEMENT WITH BASELINE, BY LANGUAGE ===")
    print("  share of headlines whose English still lands close enough to the")
    print("  baseline's to merge the same way (TF-IDF cosine >= 0.42)\n")
    print("model".ljust(34) + "".join(f"{c[:7]:>9} AR{'':>4}FR" for c in cases))
    for spec, per in results.items():
        row = "".join(
            f"{per[c]['ar']['same_bucket']:>10.0%}{per[c]['fr']['same_bucket']:>7.0%}"
            for c in cases if c in per
        )
        print(f"{spec:34s}{row}")

    print("\n\n=== RECALL ON KNOWN CROSS-LANGUAGE PAIRS (small sample) ===")
    for spec, per in results.items():
        cells = "  ".join(
            f"{c[:3]} {per[c]['found']}/{per[c]['pairs']}" for c in cases if c in per
        )
        false = sum(per[c]["false_merges"] for c in cases if c in per)
        print(f"{spec:34s} {cells}   false merges {false}")

    if headlines and sample_of:
        print("\n\n=== ARABIC HEADLINES, SIDE BY SIDE ===")
        clusters = cases[sample_of][0]
        for i in next(iter(headlines.values())):
            print(f"\n  AR  {clusters[i][0]['title'][:110]}")
            for spec, hl in headlines.items():
                print(f"  {spec.split(':')[-1][:16]:18s} {hl.get(i, '')[:100]}")


if __name__ == "__main__":
    main()
