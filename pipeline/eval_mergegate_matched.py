#!/usr/bin/env python3
"""Codex's controlled test of packed Jev (turn 058), on the 23/09 fixture.

Four arms over the same bge-m3 K=10 neighbour pool, same rule text, same
evidence (English headlines only), live blogs excluded as in production:
  A1  packed, original candidate order        A2  identical repeat (noise floor)
  B   packed, shuffled candidate order        C   pairwise, identical wording
Then union-find over A1's max-pooled scores to count bad components.
Every directional score, neighbour list and position is saved.
"""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cluster, junkgate  # noqa: E402

FIX = ROOT / "fixtures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("matched.json")
K = 10
RULES = (
    "Two headlines are the SAME STORY when they report one identifiable incident, case, "
    "decision or process: the event itself, later updates of it (new figures, new times), "
    "regional and national versions of the same figure, direct reactions to it, and "
    "analysis of it. Sharing only a topic (the election, the economy, Western Sahara), an "
    "institution or a place is NOT enough. A live blog covering many developments is never "
    "the same story as anything."
)
GK = junkgate._key()
DK = next(l.split("=", 1)[1].strip() for l in open(ROOT.parent / ".env") if l.startswith("DEEPINFRA_API_KEY="))

d = json.loads((FIX / "merge-2026-09-23.scored.json").read_text())
S = d["stories"]; pos_of = {s["k"]: i for i, s in enumerate(S)}
labels = {}
for x in json.loads((FIX / "merge-2026-09-23.labels-tonio-rules.json").read_text()):
    labels[tuple(sorted((pos_of[x["a"]], pos_of[x["b"]])))] = x["label"]
for x in json.loads((FIX / "merge-2026-09-23.top90-labels.json").read_text()):
    labels[tuple(sorted((x["a"], x["b"])))] = x["label"]
live = {i for i, s in enumerate(S)
        if s["en"].lstrip().upper().startswith("LIVE")
        or any(cluster.is_live_blog({"title": t}) for t in s.get("orig") or [])}
keep = [i for i in range(len(S)) if i not in live]

body = json.dumps({"model": "BAAI/bge-m3", "input": [S[i]["en"] for i in keep]}).encode()
r = json.loads(urllib.request.urlopen(urllib.request.Request(
    "https://api.deepinfra.com/v1/openai/embeddings", data=body,
    headers={"Authorization": f"Bearer {DK}", "Content-Type": "application/json"}), timeout=120).read())
E = np.array([e["embedding"] for e in sorted(r["data"], key=lambda e: e["index"])])
E /= np.linalg.norm(E, axis=1, keepdims=True); sim = E @ E.T
nbrs = {}
for a, i in enumerate(keep):
    order = [keep[b] for b in np.argsort(-sim[a]) if b != a][:K]
    nbrs[i] = order


def packed(i, cands):
    state = RULES + "\n\nMAIN: " + S[i]["en"] + "\n" + "\n".join(
        f"Candidate {c + 1}: {S[j]['en']}" for c, j in enumerate(cands))
    qs = {f"c{c + 1}": {"type": "boolean",
                        "instructions": f"Does Candidate {c + 1} report the same story as MAIN?"}
          for c in range(len(cands))}
    got = junkgate._evaluate(state, qs, GK) or {}
    return {(i, j): (got.get(f"c{c + 1}"), c + 1) for c, j in enumerate(cands)}


def pairwise(ij):
    i, j = ij
    state = RULES + "\n\nMAIN: " + S[i]["en"] + "\nCandidate 1: " + S[j]["en"]
    got = junkgate._evaluate(state, {"c1": {"type": "boolean",
        "instructions": "Does Candidate 1 report the same story as MAIN?"}}, GK) or {}
    return ij, got.get("c1")


def run_packed(shuffle_seed=None):
    rng = random.Random(shuffle_seed)
    jobs = []
    for i in keep:
        c = list(nbrs[i])
        if shuffle_seed is not None:
            rng.shuffle(c)
        jobs.append((i, c))
    out = {}
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(lambda jc: packed(*jc), jobs):
            out.update(res)
    return out


t0 = time.time()
A1 = run_packed(); A2 = run_packed(); B = run_packed(shuffle_seed=17)
dirs = list(A1)
rng = random.Random(5)
sample = [ij for ij in dirs if tuple(sorted(ij)) in labels or (A1[ij][0] or 0) >= 0.9]
rest = [ij for ij in dirs if ij not in set(sample)]; rng.shuffle(rest); sample += rest[:150]
with ThreadPoolExecutor(8) as ex:
    C = dict(ex.map(pairwise, sample))
print(f"{junkgate.stats()}  ({time.time() - t0:.0f}s)")

OUT.write_text(json.dumps({
    "rules": RULES, "K": K, "live_excluded": sorted(live), "neighbours": {str(k): v for k, v in nbrs.items()},
    "A1": {f"{i},{j}": v for (i, j), v in A1.items()}, "A2": {f"{i},{j}": v for (i, j), v in A2.items()},
    "B": {f"{i},{j}": v for (i, j), v in B.items()}, "C": {f"{i},{j}": v for (i, j), v in C.items()},
}))


def sc(arm, ij):
    v = arm.get(ij)
    return v[0] if isinstance(v, tuple) else v


def compare(name, X, Y, keys):
    ks = [k for k in keys if sc(X, k) is not None and sc(Y, k) is not None]
    diffs = [abs(sc(X, k) - sc(Y, k)) for k in ks]
    cross = {t: sum((sc(X, k) >= t) != (sc(Y, k) >= t) for k in ks) for t in (0.9, 0.7)}
    print(f"  {name:34s} n={len(ks):4d}  mean |diff| {np.mean(diffs):.3f}  "
          f"flip at 0.9: {cross[0.9]:3d}  flip at 0.7: {cross[0.7]:3d}")


print("\nSTABILITY (directional scores)")
compare("A1 vs A2  same order, repeated", A1, A2, dirs)
compare("A1 vs B   shuffled order", A1, B, dirs)
compare("A1 vs C   packed vs pairwise", A1, C, sample)


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / (len(p) * len(n)) if p and n else float("nan")


print("\nACCURACY on labelled directional pairs (merge vs not; unclear left out)")
for name, arm in (("A1 packed", A1), ("B  packed shuffled", B), ("C  pairwise same wording", C)):
    ks = [k for k in sample if tuple(sorted(k)) in labels and labels[tuple(sorted(k))] != "borderline"
          and sc(arm, k) is not None]
    p = [sc(arm, k) for k in ks if labels[tuple(sorted(k))] == "same"]
    n = [sc(arm, k) for k in ks if labels[tuple(sorted(k))] == "different"]
    print(f"  {name:28s} AUC {auc(p, n):.2f}  ({len(p)} merge, {len(n)} not)")

print("\nPOSITION: A1 mean score of true merges by candidate slot (1 = nearest)")
by = {}
for (i, j), (v, slot) in A1.items():
    if v is not None and labels.get(tuple(sorted((i, j)))) == "same":
        by.setdefault(slot, []).append(v)
print("  " + "  ".join(f"{s}:{np.mean(by[s]):.2f}" for s in sorted(by)))

print("\nCOMPONENTS: union-find over max(A1 both directions)")
mx = {}
for (i, j), (v, _) in A1.items():
    if v is not None:
        k = tuple(sorted((i, j))); mx[k] = max(v, mx.get(k, 0))
for t in (0.9, 0.8, 0.7):
    parent = {i: i for i in keep}
    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (a, b), v in mx.items():
        if v >= t:
            parent[f(a)] = f(b)
    comps = {}
    for i in keep:
        comps.setdefault(f(i), []).append(i)
    big = sorted((c for c in comps.values() if len(c) > 1), key=len, reverse=True)
    wrong = unc = right = 0
    for c in big:
        for x in range(len(c)):
            for y in range(x + 1, len(c)):
                lab = labels.get(tuple(sorted((c[x], c[y]))))
                wrong += lab == "different"; unc += lab == "borderline"; right += lab == "same"
    print(f"  >= {t}: {len(big)} merged stories, sizes {[len(c) for c in big[:8]]}"
          f"{'...' if len(big) > 8 else ''} | labelled pairs inside: {right} merge, "
          f"{wrong} NOT-merge, {unc} unclear")
    if t == 0.9:
        for c in big[:2]:
            print("     largest: " + " / ".join(S[i]["en"][:38] for i in c[:9]))
