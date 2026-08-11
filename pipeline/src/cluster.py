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
import re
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
#
# But 0.40 was too strict: a prolific outlet's own two angles on one event
# never merged (SNRT wrote three takes on the Colombia recognition; two joined
# only below 0.33). A threshold sweep on a full real corpus showed why 0.28:
# raising it breaks TRUE same-outlet merges (the SNRT Colombia triple, at 0.33)
# BEFORE it removes the false ones (two SNRT sport pairs sharing tournament
# vocabulary survive even 0.36). So 0.28 takes the true merges and accepts the
# sport noise, which triage marks off_beat anyway. Template noise (currency
# updates, forecasts) is already removed by the junk filter upstream.
EDGE_THRESHOLD_CROSS = 0.22
EDGE_THRESHOLD_SAME = 0.28


# Borderline edges must rest on a DISCRIMINATIVE shared term, not generic
# vocabulary. Measured failure: a wheat-import story joined a migration cluster
# on a single 0.238 edge whose only shared words were "Le Maroc" and "le
# retour". The two-tier threshold cannot see that, because cosine similarity
# does not care whether the overlap is a named entity or a stopword-adjacent
# noun - and with only ~150 documents in a daily window, IDF is too unstable to
# damp common words on its own.
#
# This is the literature's premise made explicit: an event is individuated by
# its named entities, so an edge that shares none is not evidence of an event.
STRONG_EDGE = 0.35          # above this, similarity speaks for itself
MAX_DF_RATIO = 0.06         # a term in >6% of the day's articles is not specific
MAX_DF_ARABIC = 3           # Arabic has no case, so lean harder on rarity
# Latin can demand a capitalised token, which is strong evidence on its own.
# Arabic cannot, so one shared rare term is too weak there: "إطلاق" (launch)
# merged a doctors' digital-platform story with a Ryanair route announcement.
# Two independent shared terms is the substitute for the missing case signal.
MIN_SHARED_TERMS = {"ar": 2}
MIN_TERM_LEN = 5


def _rare_terms(items: list[dict], lang: str) -> list[set[str]]:
    """Per-item set of terms specific enough to individuate an event.

    Document frequency alone is not enough at this corpus size. Measured: with
    149 articles in the window, "retour" appeared in 7 of them and so counted as
    "rare", which was exactly the term holding the wheat-import story inside the
    migration cluster. A common noun is not a named entity; IDF cannot tell them
    apart on a single day's news.

    So for Latin scripts a term must LOOK like a name - capitalised in the
    original, or carrying a digit - as well as being rare. Arabic has no case
    distinction, so there we simply demand greater rarity.
    """
    import collections

    raw_tokens, cand = [], []
    for it in items:
        text = f"{it.get('title') or ''} {(it.get('summary') or '')[:300]}"
        words = re.findall(r"[\w\u0600-\u06ff]+", text)
        raw_tokens.append({w.lower() for w in words if len(w) >= MIN_TERM_LEN})
        if lang == "ar":
            cand.append({w for w in words if len(w) >= MIN_TERM_LEN})
        else:
            # Proper nouns and figures: "Trump", "Coopération", "2027".
            cand.append({
                w.lower() for w in words
                if len(w) >= MIN_TERM_LEN
                and (w[:1].isupper() or any(c.isdigit() for c in w))
            })

    df = collections.Counter(t for toks in raw_tokens for t in toks)
    cutoff = (
        MAX_DF_ARABIC if lang == "ar"
        else max(2, int(len(items) * MAX_DF_RATIO))
    )
    return [{t for t in c if df[t.lower()] <= cutoff} for c in cand]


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

        rare = _rare_terms(group, lang)
        g = nx.Graph()
        g.add_nodes_from(range(len(group)))
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                cross = group[i].get("source_id") != group[j].get("source_id")
                threshold = EDGE_THRESHOLD_CROSS if cross else EDGE_THRESHOLD_SAME
                score = sim[i, j]
                if score < threshold:
                    continue
                # Below STRONG_EDGE, demand specific shared terms.
                if score < STRONG_EDGE:
                    need = MIN_SHARED_TERMS.get(lang, 1)
                    if len(rare[i] & rare[j]) < need:
                        continue
                pi, pj = group[i].get("published_at"), group[j].get("published_at")
                if pi and pj:
                    score *= _time_factor(pi, pj)
                if score >= threshold:
                    g.add_edge(i, j, weight=float(score))

        # An edgeless graph means nothing in this language group is the same
        # event, which is normal on a thin day - and networkx cannot handle it:
        # modularity() computes 1 / deg_sum**2, so a total degree of zero raises
        # ZeroDivisionError. Algeria hit this on its first run (67 articles, no
        # pair over threshold); Morocco would have hit it eventually on a quiet
        # weekend. Singletons are exactly what Louvain would have returned.
        if g.number_of_edges() == 0:
            clusters.extend([[it] for it in group])
            continue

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


def merge_by_english(
    clusters: list[list[dict]],
    labels: list[dict],
    threshold: float = 0.42,
    adjudicate_fn=None,
    adjudicate_floor: float = 0.10,
    adjudicate_cap: int = 100,
) -> tuple[list[list[dict]], list[dict], int]:
    """Merge same-event clusters across languages using their English labels.

    Arabic and French clusters of one event never merge in Stage 1, because
    sparse features share no vocabulary across scripts. That is the largest
    remaining quality gap: on a real Morocco day every one of 41 Arabic stories
    and 127 French ones sat in a single-language cluster, so the Trump message,
    the Ceuta death toll and the tourism figures each appeared twice and had
    their attention mass split in half.

    Offline bridging was tried and rejected. Latin script inside Arabic titles
    (3/43, all branding), shared numerals (1 match, a false positive), and
    consonant-skeleton transliteration were all measured; the skeleton method
    reached only ~25% precision, merging a Trump telegram with an unrelated
    Gaza story. A wrong merge invents a connection between unrelated events,
    which is worse for a researcher than showing a story twice.

    So the bridge is the English headline the labeller already writes. It costs
    nothing extra, it is real translation rather than a phonetic guess, and it
    runs in one language so ordinary TF-IDF applies. Stories without a label
    are left alone rather than guessed at.
    """
    labelled = [
        i
        for i, lab in enumerate(labels)
        if lab.get("labelled") and (lab.get("headline_en") or "").strip()
    ]
    if len(labelled) < 2:
        return clusters, labels, 0

    texts = [
        f"{labels[i]['headline_en']} {labels[i].get('summary_en', '')}"
        for i in labelled
    ]
    try:
        matrix = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
    except ValueError:
        return clusters, labels, 0
    sim = cosine_similarity(matrix)

    parent = list(range(len(labelled)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = 0
    borderline: list[tuple[int, int, float]] = []
    for a in range(len(labelled)):
        for b in range(a + 1, len(labelled)):
            score = sim[a, b]
            if score < adjudicate_floor:
                continue
            ca, cb = clusters[labelled[a]], clusters[labelled[b]]
            cross_lang = not (
                {i.get("lang") for i in ca} & {i.get("lang") for i in cb}
            )
            if score >= threshold and cross_lang:
                # Auto-merge stays cross-language only. A same-language pair
                # this similar in ENGLISH but unmerged by Stage 1's sharper
                # original-language features is suspicious, not obvious - two
                # different "Interior Ministry investigates X" stories read
                # nearly alike once translated. Those go to the judge instead.
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                    merges += 1
            else:
                borderline.append((a, b, float(score)))

    # Real same-event pairs routinely land below any safe TF-IDF threshold,
    # because two newsrooms phrase one event differently ("Colombia recognises
    # Moroccan sovereignty" vs "Colombia joins supporters of Moroccan Sahara
    # amid blow to Algeria and Polisario" scored 0.24). Those borderline pairs
    # go to the LLM for a same-event verdict - the adjudication role the TDT
    # literature reserves for it. Highest-similarity first, capped so a freak
    # day cannot run up a bill.
    #
    # Same-language pairs are deliberately IN this band (a real 3-outlet story
    # - a Larache woman prosecuted over Ceuta rumours - sat split because its
    # Le360/Yabiladi pair was French/French and the old cross-language-only
    # rule never showed it to the judge). And each side carries its original
    # title alongside the English one: the judge could not know that "Larache"
    # and "Al-Araiesh" are one city from English transliterations alone, but
    # العرائش in the original settles it.
    if adjudicate_fn and borderline:
        borderline.sort(key=lambda t: -t[2])
        borderline = borderline[:adjudicate_cap]

        def evidence(k: int) -> dict:
            lead = clusters[labelled[k]][0]
            return {
                "en": labels[labelled[k]]["headline_en"],
                "orig": (lead.get("title") or "")[:140],
            }

        verdicts = adjudicate_fn(
            [(evidence(a), evidence(b)) for a, b, _ in borderline]
        )
        for (a, b, _), same in zip(borderline, verdicts):
            if same:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                    merges += 1

    if not merges:
        return clusters, labels, 0

    groups: dict[int, list[int]] = {}
    for k in range(len(labelled)):
        groups.setdefault(find(k), []).append(k)

    out_clusters, out_labels, absorbed = [], [], set()
    for root, members in groups.items():
        idxs = [labelled[m] for m in members]
        absorbed.update(idxs)
        merged: list[dict] = []
        for i in idxs:
            merged.extend(clusters[i])
        # Keep the label of the largest contributing cluster - it saw the most
        # sources and is the best-evidenced summary.
        best = max(idxs, key=lambda i: len(clusters[i]))
        out_clusters.append(merged)
        out_labels.append(labels[best])

    for i, cluster in enumerate(clusters):
        if i not in absorbed:
            out_clusters.append(cluster)
            out_labels.append(labels[i])
    return out_clusters, out_labels, merges
