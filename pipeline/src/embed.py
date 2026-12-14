"""Multilingual sentence embeddings (bge-m3 on DeepInfra).

Used wherever a shortlist is needed before Jev decides: merge candidates,
translation pairs, X post attachment and X translation copies.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

import numpy as np

MODEL = os.getenv("DIGEST_JEV_MERGE_EMBED", "BAAI/bge-m3")
URL = "https://api.deepinfra.com/v1/openai/embeddings"


def embed(texts: list[str]) -> np.ndarray | None:
    """Unit-length bge-m3 vectors, one row per text; None if the API is
    unavailable, which every caller treats as "skip this step"."""
    key = os.getenv("DEEPINFRA_API_KEY")
    if not key:
        return None
    vecs: list = []
    for start in range(0, len(texts), 64):
        body = json.dumps({"model": MODEL, "input": texts[start:start + 64]}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(URL, data=body, headers={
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
