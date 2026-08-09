"""Salience scoring.

Components are stored separately so weights can be retuned without re-running
the pipeline. Inactive ones report 0.0 rather than being approximated - a faked
signal would silently distort the ranking:

  attention_mass    ACTIVE   distinct outlets, log-damped
  recency           ACTIVE   newest item, decayed over 24h
  beat_affinity     ACTIVE   from the labeller (0 without an API key)
  alignment_entropy PARKED   still computed, weighted 0 - see README
  burst             INACTIVE needs weeks of per-country volume history

Weights below are a guess. There is no ground truth for "what she should have
read", so these are a starting point to be tuned against real reactions.
"""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from beat import beat_score

# Tuned against three live Morocco days. At attention 0.50 the ranking is
# dominated by whatever every outlet covers out of obligation - royal protocol,
# or a migration story she explicitly does not want. At beat 0.50 attention
# stops mattering at all and the corroboration signal, the thing that
# distinguishes this from a keyword dump, disappears. 0.40/0.20/0.40 keeps both:
# genuine arguments surface (a bar association blaming the government for case
# backlogs, union law returning to the agenda) while a well-corroborated story
# still reaches the page.
#
# Revisit once the LLM supplies beat_relevance - these weights are balanced
# against the heuristic in beat.py, which is coarser than a real label.
WEIGHTS = {
    "attention_mass": 0.40,
    "recency": 0.20,
    "beat_affinity": 0.40,
    "alignment_entropy": 0.0,  # parked - see README "Editorial line"
    "burst": 0.0,              # activate once history exists
}

# Per-(outlet x topic) authority is the design goal; v1 uses a flat per-outlet
# prior so that one Nawaat-style investigation is not outweighed by three
# aggregator pickups. Defaults to 1.0.
DEFAULT_AUTHORITY = 1.0


# Normalisation reference. Every component must land in [0, 1] or the weights
# lie about their own influence: raw log1p spans 0.69 (one outlet) to 2.20
# (eight), so a 0.50-weighted attention term was actually 3x more influential
# than a 0.25-weighted beat term. That is precisely why royal protocol - which
# every outlet covers by obligation - buried a 270m-dirham embezzlement trial
# at rank 84.
REFERENCE_OUTLETS = 8


def attention_mass(cluster: list[dict], authority: dict[str, float] | None = None) -> float:
    """Log-damped sum of authority over DISTINCT outlets, normalised to [0, 1].

    Distinct outlets, not articles: a wire story republished across ten sites is
    one outlet's editorial judgement repeated, not ten.
    """
    authority = authority or {}
    # Newsroom, not feed: Hespress AR + Hespress FR is one editorial judgement,
    # not two independent confirmations.
    outlets = {it.get("newsroom") or it["source_id"] for it in cluster}
    total = sum(authority.get(o, DEFAULT_AUTHORITY) for o in outlets)
    lo, hi = math.log1p(1), math.log1p(REFERENCE_OUTLETS)
    return min(1.0, max(0.0, (math.log1p(total) - lo) / (hi - lo)))


def alignment_entropy(cluster: list[dict]) -> float:
    """Shannon entropy over the editorial-line mix of the covering outlets.

    PARKED at weight 0 and hidden in the UI. The measurement is sound - low
    entropy means one camp is talking (an announcement), high entropy means the
    coverage is contested - but it is only as good as the per-outlet editorial
    line labels, which are currently an outsider's guess. Kept computed so it
    can be switched back on by changing one weight once the labels are sourced
    from someone who actually knows these outlets.
    """
    seen: dict[str, str] = {}
    for it in cluster:
        seen[it["source_id"]] = it.get("alignment", "independent")
    if len(seen) < 2:
        return 0.0
    counts = Counter(seen.values())
    total = sum(counts.values())
    h = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_h = math.log2(min(len(counts), 5)) or 1.0
    return h / max_h


def recency(cluster: list[dict], now: datetime | None = None) -> float:
    """Newest item in the cluster, decayed over 24h."""
    now = now or datetime.now(timezone.utc)
    dates = [it["published_at"] for it in cluster if it.get("published_at")]
    if not dates:
        return 0.0
    hours = (now - max(dates)).total_seconds() / 3600.0
    return math.exp(-max(hours, 0.0) / 24.0)


def burst(cluster: list[dict], baseline: float | None = None) -> float:
    """Kleinberg-style burst against the country's own baseline volume.

    Requires historical daily volume, which v1 does not retain. Returns 0.0
    until the store carries history - deliberately not approximated, because a
    fake burst signal would silently distort the ranking.
    """
    if baseline is None:
        return 0.0
    outlets = len({it.get("newsroom") or it["source_id"] for it in cluster})
    return max(0.0, math.log1p(outlets / baseline)) if baseline > 0 else 0.0


def score_cluster(
    cluster: list[dict],
    authority: dict[str, float] | None = None,
    baseline: float | None = None,
    beat: float | None = None,
    now: datetime | None = None,
) -> dict:
    """Score one cluster. `beat` None means "no LLM label", in which case the
    heuristic in beat.py stands in - see the asymmetry argument there."""
    if beat is None:
        beat = beat_score(cluster)
    components = {
        "attention_mass": attention_mass(cluster, authority),
        "alignment_entropy": alignment_entropy(cluster),
        "recency": recency(cluster, now),
        "burst": burst(cluster, baseline),
        "beat_affinity": beat,
    }
    components["salience"] = sum(WEIGHTS[k] * v for k, v in components.items())
    return components


def pick_lead(cluster: list[dict]) -> dict:
    """Lead article: prefer one with an image, then the longest body, then newest.

    An image drives the layout, so it is worth a lot visually; body length is a
    proxy for how substantial the write-up is.
    """
    return sorted(
        cluster,
        key=lambda it: (
            bool(it.get("image_url")),
            len(it.get("body") or it.get("summary") or ""),
            it.get("published_at") or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )[0]


def diversify(
    stories: list[dict],
    texts: list[str],
    lam: float = 0.72,
    limit: int = 40,
) -> list[int]:
    """Re-order by Maximal Marginal Relevance and return the new index order.

    A single mega-event fragments into many legitimately distinct sub-stories -
    on a real Morocco day, Throne Day produced five (the oath ceremony, the
    M'diq reception, the armed-forces greetings, the diaspora celebration, the
    US message), and they took five of the top thirteen slots between them.
    Merging them would be wrong: they are different events. Crowding out the
    rest of the country's news is also wrong.

    MMR resolves that by penalising a candidate for resembling what has already
    been selected, so the second Throne Day item still ranks - just not
    immediately. `lam` trades relevance against variety; 1.0 is a plain sort.
    """
    if len(stories) <= 2:
        return list(range(len(stories)))

    try:
        vec = TfidfVectorizer(sublinear_tf=True, min_df=1, max_features=20000)
        matrix = vec.fit_transform(texts)
        sim = cosine_similarity(matrix)
    except ValueError:
        return sorted(range(len(stories)), key=lambda i: -stories[i]["salience"])

    order = sorted(range(len(stories)), key=lambda i: -stories[i]["salience"])
    # Only the head of the list competes for attention; the tail keeps its
    # plain salience order so All headlines stays chronological-ish and cheap.
    head, tail = order[:limit], order[limit:]

    selected: list[int] = []
    pool = set(head)
    while pool:
        best, best_score = None, -1e9
        for i in pool:
            penalty = max((sim[i, j] for j in selected), default=0.0)
            score = lam * stories[i]["salience"] - (1 - lam) * penalty
            if score > best_score:
                best, best_score = i, score
        selected.append(best)
        pool.discard(best)
    return selected + tail
