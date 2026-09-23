#!/usr/bin/env python3
"""Where should the Jev merge cutoff sit? Replays saved packed-Jev scores at
several thresholds, on two days, with no new inference.

    python pipeline/eval_mergegate_threshold.py

Day 1 (23/09, election day): fixtures/merge-2026-09-23.matched.json arm A1,
  labels = labels-tonio-rules + top90-labels + jev70-labels.
Day 2 (24/09 run): fixtures/merge-2026-09-24.trace.json `jev` report,
  labels = merge-2026-09-24.labels.json.
On both days every pair scoring >= 0.70 is labelled (Claude, blind to score,
by Tonio's five rules), so edge counts at >= 0.70 are complete. Real merges
below 0.70 are only known where some earlier sample labelled them, so
"real merges joined" is a lower bound on what is missed, not a full recall.

Labels: M = should merge, N = should not, U = unclear (e.g. polls-closing or
the vote preview against turnout - Tonio has not ruled).

Per threshold:
  edges           pairs at or above the cutoff (what union-find joins)
  edge M/N/U      their labels
  stories         merged stories (components with 2+ members) and the largest
  N inside        labelled should-NOT pairs that end up in one component
                  (bad edges plus bad joins by chaining)
  M joined        labelled should-merge pairs that end up together
"""
from __future__ import annotations

import json
from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures"
THRESHOLDS = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
NORM = {"same": "M", "different": "N", "borderline": "U", "M": "M", "N": "N", "U": "U"}


def maxpool(directional: dict) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for k, (v, _) in directional.items():
        if v is None:
            continue
        a, b = map(int, k.split(","))
        p = (min(a, b), max(a, b))
        out[p] = max(v, out.get(p, 0.0))
    return out


def day1():
    d = json.loads((FIX / "merge-2026-09-23.scored.json").read_text())
    pos = {s["k"]: i for i, s in enumerate(d["stories"])}
    lab = {}
    for x in json.loads((FIX / "merge-2026-09-23.labels-tonio-rules.json").read_text()):
        lab[tuple(sorted((pos[x["a"]], pos[x["b"]])))] = NORM[x["label"]]
    for f in ("top90-labels", "jev70-labels"):
        for x in json.loads((FIX / f"merge-2026-09-23.{f}.json").read_text()):
            lab[tuple(sorted((x["a"], x["b"])))] = NORM[x["label"]]
    m = json.loads((FIX / "merge-2026-09-23.matched.json").read_text())
    live = set(m["live_excluded"])
    nodes = [i for i in range(len(d["stories"])) if i not in live]
    lab = {p: v for p, v in lab.items() if p[0] not in live and p[1] not in live}
    return "23/09 election day", nodes, maxpool(m["A1"]), lab


def day2():
    t = json.loads((FIX / "merge-2026-09-24.trace.json").read_text())["jev"]
    lab = {tuple(sorted((x["a"], x["b"]))): NORM[x["label"]]
           for x in json.loads((FIX / "merge-2026-09-24.labels.json").read_text())}
    pairs = {tuple(map(int, k.split(","))): v for k, v in t["pairs"].items()}
    return "24/09 run", list(range(len(t["headlines"]))), pairs, lab


def components(nodes, scores, t):
    parent = {i: i for i in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), v in scores.items():
        if v >= t:
            parent[find(a)] = find(b)
    return {i: find(i) for i in nodes}


def report(name, nodes, scores, lab):
    known_m = sum(v == "M" for v in lab.values())
    print(f"\n## {name}: {len(nodes)} stories, {len(scores)} scored pairs, "
          f"{known_m} known should-merge pairs\n")
    print("| Cutoff | Edges | Edge M / N / U | Edge precision | Merged stories | Largest | "
          "N inside stories | M joined |")
    print("|---|---|---|---|---|---|---|---|")
    for t in THRESHOLDS:
        edges = [p for p, v in scores.items() if v >= t]
        em = sum(lab.get(p) == "M" for p in edges)
        en = sum(lab.get(p) == "N" for p in edges)
        eu = sum(lab.get(p) == "U" for p in edges)
        unl = len(edges) - em - en - eu
        root = components(nodes, scores, t)
        sizes: dict[int, int] = {}
        for r in root.values():
            sizes[r] = sizes.get(r, 0) + 1
        big = sorted((s for s in sizes.values() if s > 1), reverse=True)
        n_in = sum(v == "N" and root[a] == root[b] for (a, b), v in lab.items())
        m_in = sum(v == "M" and root[a] == root[b] for (a, b), v in lab.items())
        prec = f"{100 * em / (em + en):.0f}%" if em + en else "-"
        print(f"| ≥{t:.2f} | {len(edges)} | {em} / {en} / {eu}"
              f"{f' (+{unl} unlabelled)' if unl else ''} | {prec} | {len(big)} | "
              f"{', '.join(map(str, big[:3]))} | {n_in} | {m_in}/{known_m} |")


def main() -> None:
    for day in (day1, day2):
        report(*day())


if __name__ == "__main__":
    main()
