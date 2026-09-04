#!/usr/bin/env python3
"""Reference-free model evaluation: quality measured, not similarity to the incumbent.

    python pipeline/eval_models.py --countries algeria morocco

WHY THIS EXISTS, given compare_models.py already runs.

`compare_models.py` answers "can I switch without changing behaviour". That is a
FIDELITY question and it is the right question when you already trust what you
have. It cannot answer "which model is better", and it is structurally incapable
of it in two ways measured on 2026-08-20:

  - `agreement` is TF-IDF cosine against the baseline's own English. The
    baseline scores 1.0 against itself by construction, so it can never lose,
    and a candidate that translates BETTER is penalised exactly as hard as one
    that translates worse. Real case from that run: for `وزارة التربية تفند`
    Haiku produced "addresses concerns" where تفند means *refutes*; Qwen said
    "debunks" and gemma "Refutes". All three were scored as deviations.
  - `false_merges` counts a merged group as wrong unless it is a SUBSET of a
    truth group, and the truth is the incumbent's own published output. Merging
    two clusters the incumbent left apart is therefore an error even when it is
    correct.

So this file removes the incumbent from the ground truth entirely.

  QUALITY  A judge sees the Arabic source and every candidate translation in a
           per-row shuffled order, with no provenance, and returns typed ERRORS
           (hallucinated figure, wrong entity, dropped/added information,
           mistransliteration) rather than a preference. Typed errors are
           auditable; "which is nicer" is not.

  CONTROL  Some rows carry a deliberately corrupted extra translation - a
           changed number, or a dropped negation. A judge that does not catch
           those is not measuring anything, and the report says so instead of
           quietly producing a ranking.

  JUDGES   Two, from different families, reported SEPARATELY. Every candidate
           here is Anthropic, Alibaba or Google; DeepSeek is none of those and
           is the neutral one. Running a Claude judge alongside it makes family
           bias visible rather than something you have to take on trust.

  MERGE    The metric that actually matters, rebuilt without an incumbent. Every
           cross-language pair that ANY model merges goes into one pool; the
           neutral judge then decides same-event-or-not from the ORIGINAL
           Arabic and French titles, having never seen a candidate translation.
           Precision and recall are scored against that. The pool is a shared
           recall ceiling - a pair no model proposed is invisible to all of them
           equally - which is a limit, but not a bias toward any one model.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
WEB_DATA = ROOT.parent / "web" / "data"

# A judge from a different family to every candidate. Candidates are Anthropic,
# Alibaba (Qwen) and Google (gemma); DeepSeek shares a lineage with none of them.
NEUTRAL_JUDGE = "deepinfra:deepseek-ai/DeepSeek-V4-Pro"
FAMILY_JUDGE = "anthropic:claude-sonnet-5"

ERROR_TYPES = [
    "hallucinated_figure",    # a number/quantity not in the source
    "wrong_entity",           # person/place/org changed into a different one
    "dropped_information",    # a claim in the source missing from the English
    "added_information",      # a claim in the English absent from the source
    "mistransliteration",     # a name rendered so it would not be recognised
    "meaning_reversed",       # negation/polarity flipped
]


def _load_dotenv() -> None:
    try:
        lines = (ROOT.parent / ".env").read_text().splitlines()
    except OSError:
        return
    for line in lines:
        if line.strip() and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def use(spec: str):
    """Point llm.py at one provider:model and hand back the fresh module."""
    provider, _, model = spec.partition(":")
    os.environ["DIGEST_LLM"] = provider
    if model:
        os.environ["DIGEST_LLM_MODEL"] = model
    else:
        os.environ.pop("DIGEST_LLM_MODEL", None)
    for mod in ("llm", "label"):
        sys.modules.pop(mod, None)
    import llm  # noqa: PLC0415 - re-imported so it picks up the new env
    return llm


def build_case(country: str) -> tuple[list[list[dict]], list[set[int]]]:
    """Per-language clusters from the published digest (same shape as the bake-off)."""
    digest = json.loads((WEB_DATA / f"{country}.json").read_text())
    clusters: list[list[dict]] = []
    for story in digest["stories"]:
        by_lang: dict[str, list[dict]] = {}
        for article in story["articles"]:
            by_lang.setdefault(article.get("lang") or "und", []).append(
                {"title": article.get("title"), "lang": article.get("lang")}
            )
        for items in by_lang.values():
            clusters.append(items)
    return clusters, []


def translate(spec: str, clusters: list[list[dict]], country: str | None = None) -> list[dict]:
    """Triage every cluster with one model, through the pipeline's real prompt."""
    use(spec)
    import label  # noqa: PLC0415
    triaged = label.triage_clusters(clusters, cache_path=None, country=country)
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


# ---- Planted errors, so the judge itself is under test.

_NUM = re.compile(r"\b(\d[\d,]*)\b")


def corrupt(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Break a translation in a way a competent judge must notice."""
    m = list(_NUM.finditer(text))
    if m:
        hit = rng.choice(m)
        original = hit.group(1)
        digits = original.replace(",", "")
        bogus = str(int(digits) + 7 if digits.isdigit() else 7)
        if bogus != digits:
            return (
                text[: hit.start(1)] + bogus + text[hit.end(1) :],
                "hallucinated_figure",
            )
    for neg, repl in ((" not ", " "), (" no ", " "), ("n't ", " ")):
        if neg in text:
            return text.replace(neg, repl, 1), "meaning_reversed"
    return None


# ---- Quality: blind, typed, shuffled.

QUALITY_SYSTEM = """You grade English translations of Arabic news headlines.

For each item you get the Arabic source and several candidate English
translations labelled A, B, C... The labels are randomised and carry NO
information: they are not ranked, and the same label is a different translator
on every item. Judge only what is in front of you.

For every candidate return:
  errors  - a list drawn ONLY from this vocabulary, empty if there are none:
      hallucinated_figure  a number or quantity that is not in the Arabic
      wrong_entity         a person, place or organisation turned into a
                           different one
      dropped_information  a claim present in the Arabic and missing in English
      added_information    a claim in the English that the Arabic does not make
      mistransliteration   a name spelled so a reader could not recognise it
                           (judge the NAME, not British/American spelling)
      meaning_reversed     negation or polarity flipped
  faithful - 1 to 5. 5 = a reader of the English learns exactly what a reader
             of the Arabic learns. 1 = it misleads them.

Be strict about errors and ignore style. Terser is not worse. British and
American spelling are equal. A dropped source-attribution suffix such as
"- الوطن : الخبر" is NOT dropped_information; it is feed furniture.
Return one entry per candidate, in the order given."""

QUALITY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["i", "verdicts"],
                "properties": {
                    "i": {"type": "integer"},
                    "verdicts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["label", "errors", "faithful"],
                            "properties": {
                                "label": {"type": "string"},
                                "errors": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": ERROR_TYPES},
                                },
                                # 1-5; Anthropic's structured-output subset
                                # rejects minimum/maximum, so the range lives
                                # in the prompt and is clamped on read.
                                "faithful": {"type": "integer"},
                            },
                        },
                    },
                },
            },
        }
    },
}

LABELS = "ABCDEFGH"


def judge_quality(
    judge: str,
    rows: list[dict],
    batch: int = 8,
) -> dict[str, dict]:
    """Score every candidate blind. `rows` carry {arabic, cands: {name: text}}.

    The order is shuffled PER ROW, so a judge with a positional habit - a real
    effect in LLM graders - cannot systematically favour one model. Nothing in
    the payload names a provider.
    """
    llm = use(judge)
    rng = random.Random(20260821)
    out: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "faithful": 0, "errors": defaultdict(int), "clean": 0}
    )

    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        payload, keymap = [], []
        for n, row in enumerate(chunk):
            names = list(row["cands"])
            rng.shuffle(names)
            keymap.append(names)
            payload.append(
                {
                    "i": n,
                    "arabic": row["arabic"],
                    "candidates": [
                        {"label": LABELS[k], "english": row["cands"][nm]}
                        for k, nm in enumerate(names)
                    ],
                }
            )
        got = llm.complete_json(
            QUALITY_SYSTEM, payload, QUALITY_SCHEMA, max_tokens=6000, tag="judge"
        )
        if not got:
            print(f"    judge {judge}: batch {start} returned nothing")
            continue
        for item in got.get("items") or []:
            n = item.get("i")
            if not isinstance(n, int) or not 0 <= n < len(chunk):
                continue
            for v in item.get("verdicts") or []:
                pos = LABELS.find(str(v.get("label", "")).strip()[:1])
                if pos < 0 or pos >= len(keymap[n]):
                    continue
                name = keymap[n][pos]
                rec = out[name]
                rec["n"] += 1
                rec["faithful"] += max(1, min(5, int(v.get("faithful") or 0)))
                errs = [e for e in (v.get("errors") or []) if e in ERROR_TYPES]
                for e in errs:
                    rec["errors"][e] += 1
                if not errs:
                    rec["clean"] += 1
        print(f"    judge {judge}: {min(start + batch, len(rows))}/{len(rows)}",
              flush=True)
    return out


# ---- Merge: ground truth that no candidate helped build.

SAMEEVENT_SYSTEM = """You decide whether two news headlines report THE SAME
EVENT. They come from different outlets, usually in different languages, on the
same day and the same country.

Same event means the same happening: one decision, one incident, one
announcement. Two separate things about one topic are NOT the same event - two
different fires, two different ministers resigning, two matches in one
tournament. An event and a reaction to it are not the same event.

Transliteration varies between outlets; the same city or person can look
different in Arabic and French (Larache / العرائش). Judge the event.

Return same_event true or false, and confidence 1-5, for every pair."""

SAMEEVENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pairs"],
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["i", "same_event", "confidence"],
                "properties": {
                    "i": {"type": "integer"},
                    "same_event": {"type": "boolean"},
                    "confidence": {"type": "integer"},  # 1-5, clamped on read
                },
            },
        }
    },
}


def proposed_pairs(clusters: list[list[dict]], labels: list[dict]) -> set[frozenset]:
    """Cross-language pairs this model's translations put in one group."""
    from cluster import merge_by_english  # noqa: PLC0415

    merged, _, _, _ = merge_by_english(clusters, list(labels), adjudicate_fn=None, auto_merge=True)
    index_of = {id(item): i for i, c in enumerate(clusters) for item in c}
    pairs: set[frozenset] = set()
    for group in merged:
        idx = sorted({index_of[id(it)] for it in group if id(it) in index_of})
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if clusters[i][0].get("lang") != clusters[j][0].get("lang"):
                    pairs.add(frozenset((i, j)))
    return pairs


def adjudicate_pool(
    judge: str,
    clusters: list[list[dict]],
    pool: list[frozenset],
    batch: int = 12,
) -> dict[frozenset, bool]:
    """Same-event truth from the ORIGINAL titles only.

    The judge never sees a candidate's English, so no model's translation can
    shape the ground truth it is then scored against. That is the whole point.
    """
    llm = use(judge)
    truth: dict[frozenset, bool] = {}
    for start in range(0, len(pool), batch):
        chunk = pool[start : start + batch]
        payload = []
        for n, pair in enumerate(chunk):
            i, j = sorted(pair)
            payload.append(
                {
                    "i": n,
                    "a": {"title": clusters[i][0].get("title"),
                          "lang": clusters[i][0].get("lang")},
                    "b": {"title": clusters[j][0].get("title"),
                          "lang": clusters[j][0].get("lang")},
                }
            )
        got = llm.complete_json(
            SAMEEVENT_SYSTEM, payload, SAMEEVENT_SCHEMA, max_tokens=3000, tag="truth"
        )
        for row in (got or {}).get("pairs") or []:
            n = row.get("i")
            if isinstance(n, int) and 0 <= n < len(chunk):
                truth[chunk[n]] = bool(row.get("same_event"))
        print(f"    truth: {min(start + batch, len(pool))}/{len(pool)}", flush=True)
    return truth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--countries", nargs="+", default=["algeria", "morocco"])
    ap.add_argument("--quality-sample", type=int, default=60,
                    help="Arabic headlines sent to the judges")
    ap.add_argument("--judges", nargs="+",
                    default=[NEUTRAL_JUDGE, FAMILY_JUDGE])
    args = ap.parse_args()
    _load_dotenv()
    rng = random.Random(20260821)

    for country in args.countries:
        if not (WEB_DATA / f"{country}.json").exists():
            print(f"skipping {country}: no digest built")
            continue
        clusters, _ = build_case(country)
        print(f"\n=== {country}: {len(clusters)} single-language clusters", flush=True)

        labels: dict[str, list[dict]] = {}
        for spec in args.models:
            labels[spec] = translate(spec, clusters, country)
            done = sum(1 for x in labels[spec] if x["labelled"])
            print(f"    translated {spec:46s} {done}/{len(clusters)}", flush=True)

        # ---- QUALITY, on a stratified Arabic sample. Numeric and quoted
        # headlines are oversampled on purpose: they are where the failures that
        # actually disqualify a model live, and a uniform sample buries them.
        ar = [i for i, c in enumerate(clusters) if c[0].get("lang") == "ar"
              and all(labels[s][i]["labelled"] for s in args.models)]
        digits = [i for i in ar if re.search(r"[0-9٠-٩]", clusters[i][0]["title"])]
        plain = [i for i in ar if i not in set(digits)]
        rng.shuffle(digits)
        rng.shuffle(plain)
        half = args.quality_sample // 2
        pick = digits[:half] + plain[: args.quality_sample - len(digits[:half])]

        rows, controls = [], 0
        for i in pick:
            cands = {s: labels[s][i]["headline_en"] for s in args.models}
            # One row in four carries a planted error as an EXTRA candidate, so
            # no real model is penalised for the control's presence.
            if rng.random() < 0.25:
                victim = rng.choice(list(cands))
                broken = corrupt(cands[victim], rng)
                if broken:
                    cands["__control__"] = broken[0]
                    controls += 1
            rows.append({"arabic": clusters[i][0]["title"], "cands": cands, "i": i})
        print(f"    quality sample {len(rows)} Arabic headlines "
              f"({len(digits[:half])} numeric), {controls} with a planted error",
              flush=True)

        for judge in args.judges:
            print(f"\n  --- QUALITY, judged by {judge}", flush=True)
            res = judge_quality(judge, rows)
            ctl = res.get("__control__")
            if ctl and ctl["n"]:
                caught = 1 - ctl["clean"] / ctl["n"]
                verdict = "TRUSTWORTHY" if caught >= 0.6 else "NOT TRUSTWORTHY"
                print(f"    control: planted errors caught {caught:.0%} "
                      f"({ctl['n']} seen) -> judge {verdict}")
            else:
                print("    control: none seen - treat this judge's numbers with care")
            print(f"\n    {'model':46s} {'faithful':>9} {'clean':>7}   errors")
            for spec in args.models:
                r = res.get(spec)
                if not r or not r["n"]:
                    print(f"    {spec:46s}        no verdicts")
                    continue
                errs = ", ".join(f"{k} {v}" for k, v in
                                 sorted(r["errors"].items(), key=lambda x: -x[1]))
                print(f"    {spec:46s} {r['faithful']/r['n']:>9.2f} "
                      f"{r['clean']/r['n']:>6.0%}   {errs or '-'}")

        # ---- MERGE, against truth no candidate helped build.
        props = {s: proposed_pairs(clusters, labels[s]) for s in args.models}
        pool = sorted({p for s in props for p in props[s]}, key=sorted)
        print(f"\n  --- MERGE: {len(pool)} distinct cross-language pairs proposed "
              f"by at least one model", flush=True)
        if not pool:
            continue
        truth = adjudicate_pool(args.judges[0], clusters, pool)
        real = {p for p, ok in truth.items() if ok}
        print(f"    of those, the neutral judge calls {len(real)} the same event\n")
        print(f"    {'model':46s} {'proposed':>9} {'correct':>8} {'precision':>10} {'recall':>8}")
        for spec in args.models:
            got = props[spec]
            hit = len(got & real)
            prec = hit / len(got) if got else 0.0
            rec = hit / len(real) if real else 0.0
            print(f"    {spec:46s} {len(got):>9} {hit:>8} {prec:>10.0%} {rec:>8.0%}")
        print("\n    Recall is against the POOL, so a pair no model proposed is\n"
              "    invisible to every model equally - a shared ceiling, not a bias.")


if __name__ == "__main__":
    main()
