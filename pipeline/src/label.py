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

# Hidden by default at render time. Deliberately *classified and hidden* rather
# than dropped at ingest, so a misclassification is recoverable.
EXCLUDED_TOPICS = {"sport", "lifestyle and leisure", "weather"}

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
                    "is_press_freedom": {"type": "boolean"},
                    "beat_relevance": {"type": "integer"},
                },
                "required": [
                    "id",
                    "headline_en",
                    "summary_en",
                    "iptc_topic",
                    "is_press_freedom",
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
take up arms. Her actual reading also skews heavily toward ECONOMY AND \
INSTITUTIONS - roughly a third of what she read in her previous service was \
economic and financial news. Weight that accordingly.

NOT her beat: sport, celebrity, lifestyle, routine weather. Wildfires and \
disasters ARE in scope.

MIGRATION AND FOREIGN AFFAIRS ARE A QUESTION OF FRAMING, NOT TOPIC. A country \
arguing with itself is in scope even when the subject is migration or another \
state: the state's duty to its own nationals, who organised a border crossing, a \
human-rights council investigating, parties or parliament rowing about it. What \
is NOT in scope is the same subject as foreign wire copy - arrival tallies, \
readmission diplomacy or another country's domestic politics, written from \
Madrid or Brussels with no domestic argument in it. Judge by whether people in \
the country are arguing, not by the nouns in the headline.

For each story return:
- headline_en: a specific English headline for the STORY, not a translation of \
one article. Name the actors and the place. No clickbait, no hedging.
- summary_en: AT MOST 2 sentences and AT MOST 240 characters. Say what happened \
and why it matters domestically. If the headline already says it, return an empty \
string rather than padding. Do not editorialise or speculate beyond the sources.
- iptc_topic: the single best-fitting IPTC top-level topic.
- is_press_freedom: true if this concerns journalists, media regulation, or \
press freedom. Set this even when iptc_topic is 'arts, culture, entertainment \
and media', so the story is not filtered out with entertainment.
- beat_relevance: 0-10 against the beat described above.

Headlines and summaries in English. Base everything strictly on the supplied \
text; if the sources are thin, write a shorter summary rather than inventing \
detail."""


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


def _fingerprint(cluster: list[dict]) -> str:
    """Identity of a story's *inputs*, so an unchanged story is not re-labelled.

    Stories persist across days. Without this, a story on its fourth day is sent
    to the model four times with byte-identical input. Keyed on the set of
    article URLs: if a new report joins the cluster the fingerprint changes and
    the story is relabelled, which is exactly when the headline should be
    revisited.
    """
    urls = sorted(it.get("url") or "" for it in cluster)
    return hashlib.sha256("\n".join(urls).encode()).hexdigest()[:16]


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
            "is_press_freedom": False,
            "beat_relevance": 5,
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


def is_excluded(label: dict) -> bool:
    """Hidden-by-default check, applied at render time rather than at ingest."""
    topic = label.get("iptc_topic", "")
    if label.get("is_press_freedom"):
        return False
    if topic in EXCLUDED_TOPICS:
        return True
    # Keep `mass media` but drop the arts/entertainment side of that branch.
    return topic == "arts, culture, entertainment and media"
