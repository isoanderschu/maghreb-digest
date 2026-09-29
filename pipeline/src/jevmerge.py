"""Cross-language story merging: embeddings shortlist, Jev decides.

This is the only merge step. The TF-IDF + Qwen judge it replaced was removed
on 2026-09-24 (on the 24/09 run the pairs only Qwen merged were 32 right, 20
wrong, 17 unclear; only-Jev pairs 26 right, 0 wrong, 8 unclear; Qwen took
~500 s against Jev's ~20 s).

1. Embed each story's English headline once (BAAI/bge-m3 via DeepInfra, about
   0.005 cents a day). Comparing every pair afterwards is free arithmetic.
2. Shortlist each story's K=10 nearest neighbours. Embeddings alone rank badly
   (on a busy day everything on one topic sits close together), so they only
   shortlist.
3. ONE Jev call per story: the rule text, MAIN, and the ten candidates, with
   ten independent yes/no questions. Jev bills input tokens only, so this is
   ~12x cheaper than one call per pair (~$0.008 a day) at almost the same
   accuracy (AUC 0.91 vs 0.93 with identical wording).
4. Score each pair from both sides and keep the higher (a true duplicate in
   slot 1 averages 0.87, in slots 7-10 0.62-0.72 - a measured position effect,
   partly offset by the second direction).
5. Merge at >= 0.85, union-find over those edges. Chosen from
   eval_mergegate_threshold.py on two fully labelled days (every pair >= 0.70):
   0.85 keeps 96-100% of edges correct and joins 125/164 and 100/146 known
   merges, against 85 and 78 at 0.90. Its only wrong joins pull the vote
   preview / polls-closing pieces into the election-day turnout story. At 0.80
   bad joins jump (17 on election day) and at 0.75 turnout becomes a 24-28
   story blob.

The rule text is Tonio's five rulings of 2026-09-24. Live blogs never reach
this step (cluster.mergeable), so the fifth rule is enforced in code rather
than asked of the model. If either API is down nothing merges: a missed merge
shows a story twice, a wrong one invents a connection.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import junkgate
from cluster import mergeable

EMBED_MODEL = os.getenv("DIGEST_JEV_MERGE_EMBED", "BAAI/bge-m3")
EMBED_URL = "https://api.deepinfra.com/v1/openai/embeddings"
K = int(os.getenv("DIGEST_JEV_MERGE_K", "10"))
THRESHOLD = float(os.getenv("DIGEST_JEV_MERGE_THRESHOLD", "0.85"))

RULES = (
    "Two headlines are the SAME STORY when they report one identifiable incident, case, "
    "decision or process: the event itself, later updates of it (new figures, new times), "
    "regional and national versions of the same figure, direct reactions to it, and "
    "analysis of it. Sharing only a topic (the election, the economy, a border dispute), an "
    "institution or a place is NOT enough. A live blog covering many developments is never "
    "the same story as anything."
)


def _embed(texts: list[str]) -> np.ndarray | None:
    key = os.getenv("DEEPINFRA_API_KEY")
    if not key:
        return None
    vecs: list = []
    for start in range(0, len(texts), 64):
        body = json.dumps({"model": EMBED_MODEL, "input": texts[start:start + 64]}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(EMBED_URL, data=body, headers={
                    "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read())
                vecs += [e["embedding"] for e in sorted(data["data"], key=lambda e: e["index"])]
                break
            except Exception:
                if attempt == 3:
                    return None
                time.sleep(2 * (attempt + 1))
    E = np.array(vecs, dtype=float)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return E


def extend_to_leads(
    comps: list[list[int]], pair: dict[tuple[int, int], float],
    size: list[int], bar: float,
) -> tuple[list[list[int]], list[tuple[int, int, float]]]:
    """Second, looser pass for one running story told in many pieces.

    Tonio, 2026-09-29 ("Option A"): Iraq's Iranian-flight dispute came out as
    ~20 stories - the ban, the protests, the exemption talks, the resumption -
    because the pieces score 0.78-0.84 with each other, just under the 0.85
    bar, and a top 14 drawn from 20 small instalments skipped all of them.

    A story joins a bigger one at >= `bar` only when it matches that story's
    LEAD (its largest precursor) directly. Never through a chain: plain
    union-find at 0.80 fused the flight dispute, factional weapons, the US
    withdrawal and the public holiday into one 37-piece story on 29/09.
    Components are visited largest first, so a piece goes to the biggest
    story whose lead it matches. Pairs outside the shortlist have no score and
    never join. Returns (components, joins as (lead, piece, score))."""
    order = sorted(range(len(comps)), key=lambda c: -sum(size[a] for a in comps[c]))
    lead = {c: max(comps[c], key=lambda a: size[a]) for c in range(len(comps))}
    taken: set[int] = set()
    out, joins = [], []
    for c in order:
        if c in taken:
            continue
        taken.add(c)
        group = list(comps[c])
        for d in order:
            if d in taken:
                continue
            best = max(((pair.get((min(lead[c], b), max(lead[c], b)), 0.0), b)
                        for b in comps[d]), default=(0.0, None))
            if best[0] >= bar:
                taken.add(d)
                group += comps[d]
                joins.append((lead[c], best[1], round(best[0], 3)))
        out.append(group)
    return out, joins


def propose(clusters: list[list[dict]], labels: list[dict],
            extend_bar: float | None = None) -> dict | None:
    """Which stories to merge. Returns None if either API is unavailable.

    Pair indices are positions in the `mergeable` list (the trace's index
    space); `cluster_groups` gives the same groups as indices into `clusters`,
    ready for cluster.apply_groups.
    """
    labelled = mergeable(clusters, labels)
    if len(labelled) < 2:
        return None
    key = junkgate._key()
    if not key:
        return None
    heads = [labels[i]["headline_en"] for i in labelled]
    t0 = time.time()
    E = _embed(heads)
    if E is None:
        return None
    sim = E @ E.T
    n = len(labelled)
    k = min(K, n - 1)
    neighbours = {a: [int(b) for b in np.argsort(-sim[a]) if b != a][:k] for a in range(n)}

    before = dict(junkgate._stats)
    lock = threading.Lock()
    directional: dict[tuple[int, int], tuple[float | None, int]] = {}

    def ask(a: int) -> None:
        cands = neighbours[a]
        state = RULES + "\n\nMAIN: " + heads[a] + "\n" + "\n".join(
            f"Candidate {c + 1}: {heads[b]}" for c, b in enumerate(cands))
        qs = {f"c{c + 1}": {"type": "boolean",
                            "instructions": f"Does Candidate {c + 1} report the same story as MAIN?"}
              for c in range(len(cands))}
        got = junkgate._evaluate(state, qs, key) or {}
        with lock:
            for c, b in enumerate(cands):
                directional[(a, b)] = (got.get(f"c{c + 1}"), c + 1)

    with ThreadPoolExecutor(junkgate.WORKERS) as pool:
        list(pool.map(ask, range(n)))

    pair: dict[tuple[int, int], float] = {}
    for (a, b), (v, _) in directional.items():
        if v is None:
            continue          # a failed answer is unknown, never a low score
        p = (min(a, b), max(a, b))
        pair[p] = max(v, pair.get(p, 0.0))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = sorted(p for p, v in pair.items() if v >= THRESHOLD)
    for a, b in edges:
        parent[find(a)] = find(b)
    comps: dict[int, list[int]] = {}
    for a in range(n):
        comps.setdefault(find(a), []).append(a)
    joins: list[tuple[int, int, float]] = []
    if extend_bar:
        size = [len(clusters[i]) for i in labelled]
        merged, joins = extend_to_leads(list(comps.values()), pair, size, extend_bar)
        comps = {k: g for k, g in enumerate(merged)}
    groups = sorted((c for c in comps.values() if len(c) > 1), key=len, reverse=True)

    calls = junkgate._stats["calls"] - before["calls"]
    tokens = junkgate._stats["tokens"] - before["tokens"]
    return {
        "threshold": THRESHOLD,
        "k": k,
        "embed_model": EMBED_MODEL,
        "headlines": heads,
        "neighbours": {str(a): v for a, v in neighbours.items()},
        "directional": {f"{a},{b}": [v, slot] for (a, b), (v, slot) in directional.items()},
        "pairs": {f"{a},{b}": v for (a, b), v in pair.items()},
        "edges": [list(e) for e in edges],
        "extend_bar": extend_bar,
        "lead_joins": [list(j) for j in joins],
        "groups": groups,
        "cluster_groups": [[labelled[a] for a in g] for g in groups],
        "stats": {
            "stories": n,
            "calls": calls,
            "failed": junkgate._stats["errors"] - before["errors"],
            "tokens": tokens,
            "cost_usd": round(tokens / 1e6 * 0.042, 5),
            "seconds": round(time.time() - t0, 1),
        },
    }

