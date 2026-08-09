"""LLM labelling: English headline, English summary, IPTC topic, beat relevance.

This is the only LLM step in the daily pipeline. It runs *after* clustering, on
stories rather than articles - roughly 40 calls' worth of input per country
instead of 375, and each story carries more text than any single article, so the
classification is both cheaper and better.

Degrades gracefully: with no ANTHROPIC_API_KEY the digest still publishes, using
the lead article's original-language headline and no English summary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

# IPTC Media Topics, top level. A published standard rather than a homemade list:
# it is already translated into Arabic and French, and its hierarchy lets us
# exclude `arts/entertainment` while keeping `mass media` - where press-freedom
# stories live.
IPTC_TOPICS = [
    "arts, culture, entertainment and media",
    "conflict, war and peace",
    "crime, law and justice",
    "disaster, accident and emergency incident",
    "economy, business and finance",
    "education",
    "environment",
    "health",
    "human interest",
    "labour",
    "lifestyle and leisure",
    "politics",
    "religion",
    "science and technology",
    "society",
    "sport",
    "weather",
]

# How central a story is to her beat. An ordinal set rather than a 0-10 integer:
# fine-grained *labels* measurably outperform both binary yes/no and raw numeric
# scores for this kind of pointwise relevance judgement (Zhuang et al., NAACL
# 2024), because a model asked for a number produces noisy, poorly-calibrated
# output on partially-relevant documents.
BEAT_LEVELS = ["central", "relevant", "marginal", "off_beat"]

# What the label is worth as a ranking signal, and whether it reaches the ranked
# view at all.
BEAT_WEIGHT = {"central": 1.0, "relevant": 0.7, "marginal": 0.35, "off_beat": 0.0}

# There is deliberately NO excluded-topic list.
#
# A previous version hid the topics `sport`, `lifestyle and leisure`, `weather`
# and the whole `arts, culture, entertainment and media` branch. Every one of
# those was wrong, for the same reason: the SUBJECT of a story does not decide
# whether it is her beat, the FRAMING does. A league match report is not her
# beat; World Cup 2030 expropriations, stadium budgets and federation corruption
# are. A festival programme is not; a prosecuted writer is. A forecast is not; a
# flood death toll is.
#
# Worse, hiding the arts/media branch created a bug we then patched inside the
# prompt: press-freedom stories live under `mass media`, inside the branch we
# were hiding, so the prompt had to carry a paragraph instructing the model to
# set a rescue flag. Fixing our own filtering bug by spending prompt tokens is
# the wrong shape of solution.
#
# Relevance now does this job on its own: `off_beat` keeps a story out of the
# ranked view, and it stays in All headlines either way. One mechanism, based on
# judgement rather than taxonomy.

# Haiku is the right tier for this job: short summarisation plus a fixed-enum
# classification, with the schema doing the structural work. Roughly 5x cheaper
# than Opus on input and output.
#
# Note Haiku 4.5 does NOT accept `output_config.effort` (it 400s), and its
# thinking config uses the older budget_tokens form - so we send neither, which
# is also what we want for a bounded extraction task.
MODEL = os.getenv("DIGEST_LABEL_MODEL", "claude-haiku-4-5")
EFFORT_CAPABLE = ("opus-5", "opus-4", "sonnet-5", "fable")
BATCH_SIZE = 12

# Only the first few articles of a story, truncated: the labeller needs enough
# to identify and summarise the event, not the full text of every report.
# Two articles at 450 chars is ample for a headline, two sentences and a topic,
# and this is the single biggest input-token line item. Raising either of these
# roughly doubles the monthly bill for no measured gain in label quality.
MAX_ARTICLES_PER_STORY = 2
MAX_CHARS_PER_ARTICLE = 450

SCHEMA = {
    "type": "object",
    "properties": {
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "headline_en": {"type": "string"},
                    "summary_en": {"type": "string"},
                    "iptc_topic": {"type": "string", "enum": IPTC_TOPICS},
                    "beat_relevance": {"type": "string", "enum": BEAT_LEVELS},
                },
                "required": [
                    "id",
                    "headline_en",
                    "summary_en",
                    "iptc_topic",
                    "beat_relevance",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["stories"],
    "additionalProperties": False,
}

SYSTEM = """You label clustered news stories for a daily digest read by a \
political scientist who works on North Africa at a German research institute.

Her beat is DOMESTIC AFFAIRS AND PUBLIC DISCOURSE - what a country is arguing \
about. Her own examples: a corrupt politician arrested, a school building \
collapsing, a journalist arrested, an LGBT scandal, a call to demonstrate or \
take up arms. Her reading also skews heavily toward ECONOMY AND INSTITUTIONS.

JUDGE BY FRAMING, NOT BY SUBJECT. No subject is out of scope in itself. What \
decides it is whether there is a public argument, a public institution, public \
money, or someone's rights at stake:
- SPORT: a league match report or a transfer rumour is not her beat. World Cup \
2030 construction contracts and expropriations, stadium budgets, federation \
corruption, or violence and policing around a match ARE.
- MIGRATION AND FOREIGN AFFAIRS: ALWAYS in scope, without exception. Another \
state recognising Moroccan sovereignty, a bilateral agreement, an export deal, a \
diplomatic row - all of these are her beat. Never mark a story off_beat for being \
about other countries.
- CULTURE: a festival line-up is not her beat. A banned film, a prosecuted \
writer, a censored exhibition, or a cultural institution in financial collapse \
ARE.
- WEATHER: a forecast is not her beat. A flood, a heatwave death toll, a \
wildfire or an evacuation ARE.

For each story return:
- headline_en: TRANSLATE the lead article's own headline into natural English. \
Convey the same meaning rather than the same words - fix what does not survive a \
literal rendering, keep names and places. Do NOT invent a new headline, do NOT \
summarise, do NOT add facts the headline does not state. The summary field does \
the summarising.
- summary_en: AT MOST 2 sentences and AT MOST 240 characters. Say what happened \
and why it matters domestically. If the headline already says it, return an empty \
string rather than padding. Do not editorialise or speculate beyond the sources.
- iptc_topic: prefer the topic of the ARGUMENT over the topic of the setting. A \
story about expropriations for a stadium is politics, not sport. A story about a \
prosecuted novelist is crime, law and justice, not arts. A story about journalists \
being detained is crime, law and justice.
- beat_relevance: how central this is to her beat. 'central' - she would want \
this near the top. 'relevant' - worth her time, which includes anything involving \
her country's institutions, economy or foreign relations. 'marginal' - domestic \
but minor. 'off_beat' - reserve this for the genuinely irrelevant: a match report \
or transfer rumour, a festival or TV listing, a weather forecast, a celebrity or \
human-interest item, a routine police blotter entry with no institution involved. \
Being about another country is NEVER a reason for off_beat.

Base everything strictly on the supplied text. If the sources are thin, write \
less rather than inventing detail."""


def _client():
    """None when no key is configured - the caller degrades rather than fails."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic

        return anthropic.Anthropic()
    except ImportError:
        return None


def _story_payload(idx: int, cluster: list[dict]) -> dict:
    articles = []
    for it in cluster[:MAX_ARTICLES_PER_STORY]:
        articles.append(
            {
                "source": it.get("source_name"),
                "lang": it.get("lang"),
                "title": it.get("title"),
                "text": (it.get("body") or it.get("summary") or "")[
                    :MAX_CHARS_PER_ARTICLE
                ],
            }
        )
    return {"id": idx, "articles": articles}


def _judgement_version() -> str:
    """Fingerprint of everything that decides what a label MEANS.

    Without this the cache is a trap. A first version keyed only on article URLs,
    so when the prompt was corrected - it had been contradicting itself and
    marking foreign-affairs stories off_beat - the next run happily reused 23
    stale verdicts made under the broken prompt. The bad judgements would have
    persisted for as long as those stories stayed in the window.

    Any edit to the prompt, the relevance levels or the schema now invalidates
    every cached label automatically.
    """
    material = json.dumps(
        [SYSTEM, BEAT_LEVELS, SCHEMA, MODEL, MAX_ARTICLES_PER_STORY,
         MAX_CHARS_PER_ARTICLE],
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(material.encode()).hexdigest()[:8]


def _fingerprint(cluster: list[dict]) -> str:
    """Identity of a story's *inputs*, so an unchanged story is not re-labelled.

    Stories persist across days. Without this, a story on its fourth day is sent
    to the model four times with byte-identical input. Keyed on the set of
    article URLs - if a new report joins the cluster the fingerprint changes and
    the story is relabelled, which is exactly when the headline should be
    revisited - plus the judgement version above.
    """
    urls = sorted(it.get("url") or "" for it in cluster)
    body = "\n".join(urls)
    return f"{_judgement_version()}-{hashlib.sha256(body.encode()).hexdigest()[:16]}"


def _load_cache(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(path: Path, cache: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, ensure_ascii=False))
    except OSError as exc:  # noqa: BLE001 - a cold cache costs money, not correctness
        print(f"    label cache not written: {exc}")


def label_clusters(
    clusters: list[list[dict]],
    effort: str = "medium",
    cache_path: Path | None = None,
) -> list[dict]:
    """Return one label dict per cluster, in the same order.

    Never raises: on any failure the cluster falls back to its lead headline.
    """
    fallback = [
        {
            "headline_en": (c[0].get("title") or "").strip(),
            "summary_en": "",
            "iptc_topic": "politics",
            # Unlabelled: claim nothing about relevance. beat.py scores it, and
            # `marginal` would otherwise silently override that heuristic.
            "beat_relevance": None,
            "labelled": False,
        }
        for c in clusters
    ]

    client = _client()
    if client is None or not clusters:
        return fallback

    cache = _load_cache(cache_path) if cache_path else {}
    prints = [_fingerprint(c) for c in clusters]

    labels = dict()
    todo = []
    for i, fp in enumerate(prints):
        hit = cache.get(fp)
        if hit:
            labels[i] = {**hit, "labelled": True, "cached": True}
        else:
            todo.append(i)
    if labels:
        print(f"    {len(labels)} labels reused from cache, {len(todo)} to fetch")
    if not todo:
        return [labels.get(i, fallback[i]) for i in range(len(clusters))]

    for start in range(0, len(todo), BATCH_SIZE):
        idxs = todo[start : start + BATCH_SIZE]
        payload = [_story_payload(i, clusters[i]) for i in idxs]
        try:
            output_config: dict = {
                "format": {"type": "json_schema", "schema": SCHEMA}
            }
            # `effort` is rejected outright by Haiku 4.5; only send it to the
            # model families that accept it.
            if any(tag in MODEL for tag in EFFORT_CAPABLE):
                output_config["effort"] = effort

            response = client.messages.create(
                model=MODEL,
                # ~95 output tokens per story, so a full batch needs well under
                # 2k. The cap is a bound on a pathological run, not a target.
                max_tokens=3000,
                system=SYSTEM,
                output_config=output_config,
                messages=[
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                ],
            )
            text = next(b.text for b in response.content if b.type == "text")
            for row in json.loads(text)["stories"]:
                i = row["id"]
                if not 0 <= i < len(clusters):
                    continue
                labels[i] = {**row, "labelled": True}
                cache[prints[i]] = {k: v for k, v in row.items() if k != "id"}
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the run
            print(f"    label batch {start} failed: {type(exc).__name__}: {exc}")

    if cache_path:
        _save_cache(cache_path, _prune_cache(cache, prints))
    return [labels.get(i, fallback[i]) for i in range(len(clusters))]


def _prune_cache(cache: dict, live: list[str], keep: int = 4000) -> dict:
    """Keep the cache from growing without bound across months of runs.

    Fingerprints seen in this run are always kept; older entries are trimmed to
    a ceiling. A dropped entry costs one re-label, never a wrong label.
    """
    if len(cache) <= keep:
        return cache
    live_set = set(live)
    kept = {k: v for k, v in cache.items() if k in live_set}
    for k, v in cache.items():
        if len(kept) >= keep:
            break
        kept.setdefault(k, v)
    return kept


def beat_weight(label: dict) -> float | None:
    """The label's relevance as a 0-1 ranking signal, or None if unlabelled.

    None means "no opinion", which lets beat.py's heuristic stand rather than
    overwriting it with a made-up middle value.
    """
    level = label.get("beat_relevance")
    return BEAT_WEIGHT.get(level) if level else None


def is_excluded(label: dict) -> bool:
    """Kept out of the ranked view - never out of All headlines.

    Only an explicit `off_beat` judgement hides a story. Topic plays no part:
    see the note on BEAT_LEVELS for why subject-based exclusion was removed.
    An unlabelled story is never hidden, because we have no judgement on it.
    """
    return label.get("beat_relevance") == "off_beat"
