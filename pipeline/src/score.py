"""Salience scoring.

Four components, stored separately so weights can be retuned without re-running
the pipeline. Two are fully active in v1; two need inputs that do not exist yet
and report 0.0 rather than being faked:

  attention_mass    ACTIVE   distinct outlets, log-damped
  alignment_entropy ACTIVE   how politically contested the coverage is
  burst             INACTIVE needs weeks of per-country volume history
  beat_affinity     INACTIVE needs an LLM key

Weights below are a guess. There is no ground truth for "what she should have
read", so these are a starting point to be tuned against real reactions.
"""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone

WEIGHTS = {
    "attention_mass": 0.40,
    "alignment_entropy": 0.25,
    "recency": 0.20,
    "burst": 0.0,          # activate once history exists
    "beat_affinity": 0.15,
}

# Per-(outlet x topic) authority is the design goal; v1 uses a flat per-outlet
# prior so that one Nawaat-style investigation is not outweighed by three
# aggregator pickups. Defaults to 1.0.
DEFAULT_AUTHORITY = 1.0


def attention_mass(cluster: list[dict], authority: dict[str, float] | None = None) -> float:
    """Log-damped sum of authority over DISTINCT outlets.

    Distinct outlets, not articles: a wire story republished across ten sites is
    one outlet's editorial judgement repeated, not ten.
    """
    authority = authority or {}
    outlets = {it["source_id"] for it in cluster}
    total = sum(authority.get(o, DEFAULT_AUTHORITY) for o in outlets)
    return math.log1p(total)


def alignment_entropy(cluster: list[dict]) -> float:
    """Shannon entropy over the alignment mix of the covering outlets.

    Low entropy = one political camp talking, i.e. an announcement.
    High entropy = state AND independent AND critical outlets all engaged,
    i.e. a genuine national argument. Normalised to [0, 1].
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
    outlets = len({it["source_id"] for it in cluster})
    return max(0.0, math.log1p(outlets / baseline)) if baseline > 0 else 0.0


def score_cluster(
    cluster: list[dict],
    authority: dict[str, float] | None = None,
    baseline: float | None = None,
    beat: float = 0.0,
    now: datetime | None = None,
) -> dict:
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
