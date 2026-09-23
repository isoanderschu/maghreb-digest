"""Cross-language merging by Jev, in REPORT mode: what it would merge, logged
next to what today's TF-IDF + Qwen merge actually does. Changes nothing.

The design, measured on the 23/09 fixture (pipeline/eval_mergegate_*.py and
Codex turns 054-058):

1. Embed each story's English headline once (BAAI/bge-m3 via DeepInfra, about
   0.005 cents a day). Comparing every pair afterwards is free arithmetic.
2. Shortlist each story's K=10 nearest neighbours. Embeddings alone rank badly
   (86/107 real merges in their top 300, against TF-IDF's 80) because on a busy
   day everything on one topic sits close together - so they only shortlist.
3. ONE Jev call per story: the rule text, MAIN, and the ten candidates, with
   ten independent yes/no questions. Jev bills input tokens and answers many
   questions against one shared state, so this is ~12x cheaper than one call
   per pair ($0.0077 vs $0.092 a day) at almost the same accuracy (AUC 0.91 vs
   0.93 with identical wording).
4. Score each pair from both sides and keep the higher (a true duplicate in
   slot 1 averages 0.87, in slots 7-10 0.62-0.72 - a measured position effect,
   partly offset by the second direction).
5. Would-merge at >= 0.90. At 0.90 the fixture produced 22 merged stories with
   turnout and the Tangier ballot case kept apart, as Tonio ruled; at 0.80 they
   grow to 18- and 14-story groups, at 0.70 a single 32-story blob.

The rule text is Tonio's five rulings of 2026-09-24. Live blogs are excluded
before this ever runs (cluster.is_live_blog), so the fifth rule is enforced in
code rather than asked of the model.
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
from cluster import is_live_blog

EMBED_MODEL = os.getenv("DIGEST_JEV_MERGE_EMBED", "BAAI/bge-m3")
EMBED_URL = "https://api.deepinfra.com/v1/openai/embeddings"
K = int(os.getenv("DIGEST_JEV_MERGE_K", "10"))
THRESHOLD = float(os.getenv("DIGEST_JEV_MERGE_THRESHOLD", "0.90"))

RULES = (
    "Two headlines are the SAME STORY when they report one identifiable incident, case, "
    "decision or process: the event itself, later updates of it (new figures, new times), "
    "regional and national versions of the same figure, direct reactions to it, and "
    "analysis of it. Sharing only a topic (the election, the economy, Western Sahara), an "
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


def propose(clusters: list[list[dict]], labels: list[dict]) -> dict | None:
    """Would-merge proposal over the same stories merge_by_english sees.

    Indices are positions in the `labelled` list, exactly as in
    merge_by_english and its trace, so the two can be compared pair by pair.
    Returns None if either API is unavailable - report mode must never break
    the digest.
    """
    labelled = [
        i for i, lab in enumerate(labels)
        if lab.get("labelled") and (lab.get("headline_en") or "").strip()
        and not any(is_live_blog(it) for it in clusters[i])
    ]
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
        "groups": groups,
        "stats": {
            "stories": n,
            "calls": calls,
            "failed": junkgate._stats["errors"] - before["errors"],
            "tokens": tokens,
            "cost_usd": round(tokens / 1e6 * 0.042, 5),
            "seconds": round(time.time() - t0, 1),
        },
    }


def compare(report: dict, trace: dict | None) -> dict:
    """Pair-level comparison with what today's merge affirmed (initial 'same')."""
    jev = {tuple(e) for e in report["edges"]}
    today = set()
    if trace and trace.get("pairs"):
        today = {(min(p["a"], p["b"]), max(p["a"], p["b"]))
                 for p in trace["pairs"] if p.get("initial") == "same"}
    return {
        "both": sorted(jev & today),
        "only_jev": sorted(jev - today),
        "only_today": sorted(today - jev),
    }
