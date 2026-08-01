"""Event clustering.

Follows the architecture from Miranda et al. (EMNLP 2018) and Linger & Hajblum
(2020), adapted to this volume:

  - Sparse TF-IDF, not dense embeddings, for same-language clustering. An event
    is individuated by its specific named entities; dense embeddings capture
    topical similarity ("this is about a protest"), which is the wrong
    granularity and would merge two unrelated protests. IDF does the entity
    weighting for us - rare tokens are exactly the proper nouns.
  - Separate sub-vectors for title and body with different weights, so items
    that arrive title-only still cluster on the title vector alone.
  - A similarity *graph* plus Louvain communities rather than one global cosine
    threshold, which cannot hold across both a quiet day and a crisis.
  - A Gaussian time feature (sigma = 72h) - two similar-looking events a week
    apart are usually different events.

Cross-lingual linking (Arabic <-> French clusters of the same event) needs
multilingual embeddings and activates only when an API key is configured;
see link_crosslingual().
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Cold-start values. Published per-language thresholds sit at 0.43-0.61, but
# those are fitted on full article bodies; much of our corpus is title-only, so
# the observed similarity distribution is far more compressed. These are guesses
# and are the first thing to fit once ~2 weeks of real data exist.
W_TITLE = 0.65
W_BODY = 0.35
SIGMA_HOURS = 72.0

# Two-tier threshold, split on whether the pair spans different outlets.
#
# Measured on a real Morocco day: the band between these two values contains
# both genuine cross-outlet matches (the same Trump highway announcement in
# Hespress and Yabiladi; the same wildfire alert in TelQuel and Le360) and
# spurious same-outlet ones (TelQuel's "Ces héritiers" series - eight portraits
# of different people sharing one title template). A single threshold cannot
# separate them; outlet identity can.
#
# The asymmetry is not a hack: an event is what multiple outlets independently
# decide to cover, so agreement *across* outlets is itself evidence, whereas
# repetition *within* one outlet is as likely to be a template or a standing
# series. This is the same logic the ranking uses when it counts distinct
# outlets rather than articles.
EDGE_THRESHOLD_CROSS = 0.22
EDGE_THRESHOLD_SAME = 0.40


def _time_factor(a: datetime, b: datetime) -> float:
    """Gaussian decay on publication gap (Miranda et al., sigma = 72h)."""
    dt = abs((a - b).total_seconds()) / 3600.0
    return math.exp(-(dt**2) / (2 * SIGMA_HOURS**2))


def _vectorise(texts: list[str], lang: str):
    """Word-level TF-IDF. For Arabic we also fold in character n-grams, which
    absorb the clitic-heavy morphology that word tokens alone miss."""
    if not any(t.strip() for t in texts):
        return None
    analyzer = "char_wb" if lang == "ar" else "word"
    ngram = (3, 5) if lang == "ar" else (1, 2)
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram,
        sublinear_tf=True,
        min_df=1,
        max_features=50000,
        strip_accents="unicode" if lang != "ar" else None,
    )
    try:
        return vec.fit_transform(texts)
    except ValueError:
        return None


def _similarity_matrix(items: list[dict], lang: str) -> np.ndarray | None:
    titles = [it.get("title") or "" for it in items]
    bodies = [(it.get("body") or it.get("summary") or "") for it in items]

    m_title = _vectorise(titles, lang)
    m_body = _vectorise(bodies, lang)
    if m_title is None:
        return None

    sim = W_TITLE * cosine_similarity(m_title)
    if m_body is not None:
        # Items with no body contribute nothing here; the title vector carries
        # the decision, which is the whole point of separate sub-vectors.
        has_body = np.array([1.0 if b.strip() else 0.0 for b in bodies])
        body_sim = cosine_similarity(m_body)
        mask = np.outer(has_body, has_body)
        sim = sim + W_BODY * body_sim * mask
        # Renormalise so title-only pairs are not systematically penalised.
        norm = W_TITLE + W_BODY * mask
        sim = sim / norm
    return sim


def cluster_items(items: list[dict]) -> list[list[dict]]:
    """Group items into events. Clusters within language; see module docstring."""
    clusters: list[list[dict]] = []

    by_lang: dict[str, list[dict]] = {}
    for it in items:
        by_lang.setdefault(it.get("lang", "fr"), []).append(it)

    for lang, group in by_lang.items():
        if len(group) == 1:
            clusters.append(group)
            continue

        sim = _similarity_matrix(group, lang)
        if sim is None:
            clusters.extend([[it] for it in group])
            continue

        g = nx.Graph()
        g.add_nodes_from(range(len(group)))
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                cross = group[i].get("source_id") != group[j].get("source_id")
                threshold = EDGE_THRESHOLD_CROSS if cross else EDGE_THRESHOLD_SAME
                score = sim[i, j]
                if score < threshold:
                    continue
                pi, pj = group[i].get("published_at"), group[j].get("published_at")
                if pi and pj:
                    score *= _time_factor(pi, pj)
                if score >= threshold:
                    g.add_edge(i, j, weight=float(score))

        for community in nx.community.louvain_communities(g, weight="weight", seed=42):
            clusters.append([group[i] for i in sorted(community)])

    return clusters


def link_crosslingual(clusters: list[list[dict]], embed_fn=None) -> list[list[dict]]:
    """Merge same-event clusters across languages.

    Sparse features share almost no vocabulary between Arabic and French, so
    this needs multilingual embeddings at *cluster* level (fewer, longer texts
    than articles, so better conditioned). Inactive without `embed_fn`; the
    digest simply shows the Arabic and French clusters separately.
    """
    if embed_fn is None or len(clusters) < 2:
        return clusters

    texts, index = [], []
    for i, c in enumerate(clusters):
        langs = {it.get("lang") for it in c}
        texts.append(" ".join((it.get("title") or "") for it in c[:5]))
        index.append((i, langs))

    vectors = embed_fn(texts)
    if vectors is None:
        return clusters
    sim = cosine_similarity(np.array(vectors))

    merged: dict[int, int] = {}
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            # Only bridge clusters in *different* languages.
            if index[i][1] & index[j][1]:
                continue
            if sim[i, j] >= 0.72 and j not in merged:
                merged[j] = merged.get(i, i)

    grouped: dict[int, list[dict]] = {}
    for i, c in enumerate(clusters):
        grouped.setdefault(merged.get(i, i), []).extend(c)
    return list(grouped.values())


def cluster_age_days(cluster: list[dict], now: datetime | None = None) -> int:
    """Story age in days, for the 'day N' badge."""
    now = now or datetime.now(timezone.utc)
    dates = [it["published_at"] for it in cluster if it.get("published_at")]
    if not dates:
        return 1
    return max(1, (now - min(dates)).days + 1)
