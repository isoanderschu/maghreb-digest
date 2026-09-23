#!/usr/bin/env python3
"""How good are TF-IDF, Jev and Qwen at spotting merges? Measured against labels.

    python pipeline/eval_mergegate_truth.py merge-jev-scores.json labels.json

Inputs:
  merge-jev-scores.json  eval_mergegate.py output: every candidate pair with its
                         TF-IDF score, Jev probability and Qwen's verdict
  labels.json            [{"a", "b", "label": same|different|borderline}] - a
                         human (or blind-judge) verdict on a subset of pairs

The labelled subset is NOT a random sample: it is every pair Qwen merged plus
every pair Jev or TF-IDF scored very high. So precision ("when X says merge,
is it right?") is measured fairly; recall ("how many true merges does X
find?") is only measured INSIDE that subset, and says nothing about true
merges hiding among low-scoring pairs nobody labelled.

"borderline" = same ongoing story but a different update or angle (turnout at
3 pm vs 5 pm; a party's reaction to an incident). Reported both ways:
strict counts it as NOT a merge, lenient counts it as an acceptable merge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy)


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    d = json.loads(args.scores.read_text())
    pairs = [p for p in d["pairs"] if p.get("jev") is not None]
    by_pair = {(p["a"], p["b"]): p for p in pairs}
    lab = {(x["a"], x["b"]): x["label"] for x in json.loads(args.labels.read_text())}
    L = [dict(by_pair[k], label=v) for k, v in lab.items() if k in by_pair]
    strict = lambda p: p["label"] == "same"
    lenient = lambda p: p["label"] in ("same", "borderline")

    out: list[str] = []
    w = out.append
    w(f"# Merge judges measured against blind labels — {d.get('country', '').title()} "
      f"{d.get('generated_at', '')[:10]}\n")
    w(f"{len(pairs)} candidate pairs scored. {len(L)} labelled blind "
      f"({sum(strict(p) for p in L)} same, {sum(p['label'] == 'borderline' for p in L)} "
      f"borderline, {sum(p['label'] == 'different' for p in L)} different).\n")
    w("**Strict** = only 'same' counts as a correct merge. **Lenient** = 'borderline' "
      "(same ongoing story, different update) also counts.\n")

    # 1. TF-IDF vs Jev
    w("## 1. TF-IDF and Jev: do they agree, and which one is right?\n")
    w(f"- Rank correlation over all {len(pairs)} pairs (Spearman): "
      f"**{spearman([p['tfidf'] for p in pairs], [p['jev'] for p in pairs]):.2f}**")
    top300_tfidf = {(p['a'], p['b']) for p in pairs if p['judged']}
    top300_jev = {(p['a'], p['b']) for p in sorted(pairs, key=lambda p: -p['jev'])[:300]}
    w(f"- Of the 300 pairs TF-IDF sends to Qwen and the 300 Jev would pick, "
      f"**{len(top300_tfidf & top300_jev)}** are the same pairs.")
    for name, fn in (("strict", strict), ("lenient", lenient)):
        pos = [p for p in L if fn(p)]; neg = [p for p in L if not fn(p)]
        a_j = auc([p['jev'] for p in pos], [p['jev'] for p in neg])
        a_t = auc([p['tfidf'] for p in pos], [p['tfidf'] for p in neg])
        w(f"- Separating true merges from non-merges on the labelled pairs ({name}): "
          f"Jev AUC **{a_j:.2f}**, TF-IDF AUC **{a_t:.2f}** (0.5 = coin flip, 1.0 = perfect)")
    w("")

    # 2/3. When a score is very high, is it a true merge?
    w("## 2. When Jev or TF-IDF is very high, is it a true merge?\n")
    w("| Rule | Pairs | Strict: truly same | Lenient: same or borderline |")
    w("|---|---|---|---|")
    for name, key, ts in (("Jev", "jev", (0.9, 0.8, 0.7)), ("TF-IDF", "tfidf", (0.6, 0.5, 0.4))):
        for t in ts:
            sub = [p for p in L if p[key] >= t]
            w(f"| {name} ≥ {t:.2f} | {len(sub)} | {pct(sum(strict(p) for p in sub), len(sub))} | "
              f"{pct(sum(lenient(p) for p in sub), len(sub))} |")
    w("")

    # 4. Qwen
    q = [p for p in pairs if p['judged']]
    q_same = [p for p in L if p['initial'] == 'same']
    w("## 3. How accurate is Qwen?\n")
    w(f"Qwen judged the {len(q)} pairs with the highest TF-IDF, in batches of 15.\n")
    w(f"- **When Qwen says 'same' (merge):** truly same in "
      f"**{pct(sum(strict(p) for p in q_same), len(q_same))}** strict, "
      f"{pct(sum(lenient(p) for p in q_same), len(q_same))} lenient. "
      f"The rest are merges that should not have happened.")
    q_diff_true = [p for p in L if p['initial'] == 'different' and strict(p)]
    q_diff_lab = [p for p in L if p['initial'] == 'different']
    w(f"- **When Qwen says 'different' but the pair was labelled** (high Jev/TF-IDF): "
      f"{len(q_diff_true)} of {len(q_diff_lab)} were actually the same event — duplicates Qwen missed.")
    unseen_true = [p for p in L if not p['judged'] and strict(p)]
    w(f"- **True merges Qwen never saw** (outside its TF-IDF top 300, found via high Jev): "
      f"**{len(unseen_true)}**.")
    all_true = [p for p in L if strict(p)]
    w(f"- Of all {len(all_true)} true merges in the labelled set, Qwen merged "
      f"**{pct(sum(p['initial'] == 'same' for p in all_true), len(all_true))}**.\n")

    # Agreement Qwen vs Jev
    w("## 4. Qwen and Jev: how often do they agree?\n")
    w(f"On the {len(q)} pairs Qwen judged (Jev read as 'same' at ≥ threshold):\n")
    w("| Jev threshold | Both 'same' | Both 'different' | Only Qwen 'same' | Only Jev 'same' | Agreement |")
    w("|---|---|---|---|---|---|")
    for t in (0.3, 0.5, 0.7):
        qs = [p['initial'] == 'same' for p in q]; js = [p['jev'] >= t for p in q]
        bs = sum(a and b for a, b in zip(qs, js)); bd = sum((not a) and (not b) for a, b in zip(qs, js))
        oq = sum(a and not b for a, b in zip(qs, js)); oj = sum(b and not a for a, b in zip(qs, js))
        w(f"| {t:.2f} | {bs} | {bd} | {oq} | {oj} | {pct(bs + bd, len(q))} |")
    w("\nWho was right when they disagreed (labelled pairs only, strict):\n")
    for t in (0.5,):
        only_q = [p for p in L if p['initial'] == 'same' and p['jev'] < t]
        only_j = [p for p in L if p['initial'] != 'same' and p['jev'] >= t]
        w(f"- Qwen 'same', Jev < {t}: {len(only_q)} pairs — Qwen right in "
          f"{pct(sum(strict(p) for p in only_q), len(only_q))}")
        w(f"- Jev ≥ {t}, Qwen not 'same' (incl. never judged): {len(only_j)} pairs — Jev right in "
          f"{pct(sum(strict(p) for p in only_j), len(only_j))}")
    w("\n*Precision numbers are fair. Recall numbers only cover the labelled, high-scoring "
      "pairs; true merges among low-scoring pairs were not searched for.*")

    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
