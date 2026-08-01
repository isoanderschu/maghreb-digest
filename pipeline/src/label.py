"""LLM labelling: English headline, English summary, IPTC topic, beat relevance.

This is the only LLM step in the daily pipeline. It runs *after* clustering, on
stories rather than articles - roughly 40 calls' worth of input per country
instead of 375, and each story carries more text than any single article, so the
classification is both cheaper and better.

Degrades gracefully: with no ANTHROPIC_API_KEY the digest still publishes, using
the lead article's original-language headline and no English summary.
"""
from __future__ import annotations

import json
import os
import re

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
MAX_ARTICLES_PER_STORY = 3
MAX_CHARS_PER_ARTICLE = 700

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

NOT her beat: migration, foreign policy, sport, celebrity, lifestyle, routine \
weather. Wildfires and disasters ARE in scope.

For each story return:
- headline_en: a specific English headline for the STORY, not a translation of \
one article. Name the actors and the place. No clickbait, no hedging.
- summary_en: one or two sentences of English. Say what happened and why it \
matters domestically. Do not editorialise, do not speculate beyond the sources.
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


def label_clusters(clusters: list[list[dict]], effort: str = "medium") -> list[dict]:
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

    labels = dict()
    for start in range(0, len(clusters), BATCH_SIZE):
        batch = clusters[start : start + BATCH_SIZE]
        payload = [_story_payload(start + i, c) for i, c in enumerate(batch)]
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
                max_tokens=8000,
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
                labels[row["id"]] = {**row, "labelled": True}
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the run
            print(f"    label batch {start} failed: {type(exc).__name__}: {exc}")

    return [labels.get(i, fallback[i]) for i in range(len(clusters))]


def is_excluded(label: dict) -> bool:
    """Hidden-by-default check, applied at render time rather than at ingest."""
    topic = label.get("iptc_topic", "")
    if label.get("is_press_freedom"):
        return False
    if topic in EXCLUDED_TOPICS:
        return True
    # Keep `mass media` but drop the arts/entertainment side of that branch.
    return topic == "arts, culture, entertainment and media"
