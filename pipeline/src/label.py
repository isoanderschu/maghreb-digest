"""LLM labelling, in two passes - a cost cascade.

PASS 1, TRIAGE: every story, titles only. Returns an English headline (a
translation of the lead headline) and a beat-relevance level. This is the pass
that matters structurally: the English headlines are what cross-language merging
runs on, so triaging everything is what lets an Arabic and a French cluster of
the same event become one story. Before this existed, only the top ~24 stories
were ever labelled, so 80% of stories could never merge across languages -
measured on a real day, 5 of 8 same-event AR/FR pairs were lost that way.

PASS 2, SUMMARIES: only the stories that can reach the ranked view. Returns the
two-sentence English summary and the IPTC topic. This is the expensive text and
most stories never need it - the long tail appears only in All headlines.

Both passes run on Haiku, are schema-enforced, and cache on (judgement-version,
article-URL-set) so persistent stories are not re-labelled daily and any prompt
edit invalidates every cached verdict.

Degrades gracefully: with no ANTHROPIC_API_KEY the digest still publishes, using
the lead article's original-language headline and no English summary.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import gazetteer
import llm

# IPTC Media Topics, top level. A published standard rather than a homemade list:
# it is already translated into Arabic and French.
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

# Haiku is the right tier for both passes: translation plus fixed-enum
# classification, with the schema doing the structural work.
#
# Note Haiku 4.5 does NOT accept `output_config.effort` (it 400s), and its
# thinking config uses the older budget_tokens form - so we send neither, which
# is also what we want for a bounded extraction task.
MODEL = os.getenv("DIGEST_LABEL_MODEL", "claude-haiku-4-5")
EFFORT_CAPABLE = ("opus-5", "opus-4", "sonnet-5", "fable")

# Triage batches are big because each story is only a title or two.
TRIAGE_BATCH = 30
SUMMARY_BATCH = 12

# Batches within a pass are independent HTTP calls writing to independent result
# slots, so they run concurrently. This is the lever for the slow providers:
# sequential, Qwen3-32B triaged 265 Moroccan clusters in 334s (9 batches, ~37s
# each of DeepInfra latency) against Haiku's 102s; the calls do not depend on
# one another, so waiting for each before starting the next was the whole cost.
# The per-call token-bucket in llm.py still throttles the rate-limited providers
# (Cerebras 5 RPM), so a worker count above their limit simply queues on the
# bucket rather than earning a 429. Override with DIGEST_LABEL_CONCURRENCY.
LABEL_CONCURRENCY = max(1, int(os.getenv("DIGEST_LABEL_CONCURRENCY", "6")))

# Only the first few articles of a story, truncated: the summariser needs enough
# to identify and summarise the event, not the full text of every report.
# This is the single biggest input-token line item - raising it roughly doubles
# the monthly bill for no measured gain.
MAX_ARTICLES_PER_STORY = 2
MAX_CHARS_PER_ARTICLE = 450

# The beat, shared by both prompts so the two passes cannot drift apart.
BEAT_BRIEF = """The reader is a political scientist working on North Africa at \
a German research institute.

Her beat is DOMESTIC AFFAIRS AND PUBLIC DISCOURSE - what a country is ARGUING \
ABOUT. Not what happened; what is contested. Her reading also skews heavily \
toward ECONOMY AND INSTITUTIONS.

=== GATE 1: IS THIS COUNTRY IN THE STORY? ===
Apply this BEFORE anything else, and apply it mechanically.

Ask: does THIS COUNTRY (the one whose digest this is) appear as an ACTOR, a \
PARTY, or a SUBJECT of the event itself?
  - If NO -> off_beat. ALWAYS. No exceptions, no matter how important the event \
is in world terms, and no matter that a domestic outlet chose to carry it.
  - A local outlet reporting a foreign event does NOT put this country in the \
story. Neither does a shared language, religion, region or sympathy.
  - A PRIVATE INDIVIDUAL's nationality or descent does not put the country in \
the story either. A French-Algerian influencer in a row with critics in France \
is a French story -> off_beat. It would pass only if this country's state, \
institutions or public debate were themselves engaged.

These are off_beat in EVERY one of these digests, and getting them wrong is the \
most common failure:
  - "Turkey issues an arrest warrant for Netanyahu" -> off_beat (Turkey, Israel)
  - "Trump threatens Iran's supporters" -> off_beat (USA, Iran)
  - "Six European countries condemn the E1 settlement" -> off_beat (EU, Israel)
  - "Earthquake strikes Peru" -> off_beat
A joint statement THIS COUNTRY signed, or a bilateral deal it is party to, DOES \
pass the gate - it is an actor there.

ONE NARROW EXCEPTION - ANALYSIS of a neighbour or rival, and only analysis. A \
domestic outlet arguing about what a neighbouring state's behaviour means FOR \
THIS COUNTRY ("why Rabat needs Ceuta as leverage", in an Algerian paper) is part \
of this country's own discourse -> at most 'relevant', NEVER 'central'.

That exception does NOT cover a neighbour's INTERNAL news reported straight. \
"Tunisia: the commerce minister is sacked" or "a Tunisian NGO calls Saied's \
speech racist", carried by a Moroccan broadcaster, are Tunisian domestic stories \
in which Morocco is neither actor, party nor subject -> off_beat. The Maghreb \
being one region is NOT a connection; ask only whether THIS country is in the \
event. Likewise a foreign outlet's view of a third country ("An Austrian \
magazine criticises the Makhzen", in an Algerian paper) -> off_beat.

=== GATE 2: IS THERE AN ARGUMENT? ===
JUDGE BY FRAMING, NOT BY SUBJECT. No subject is out of scope in itself. What \
decides it is whether there is a public argument, a public institution under \
challenge, public money, or someone's rights at stake.

Her own examples of what she wants - read them for their SIGNIFICANCE, not their \
surface form: a corrupt politician arrested, a school building collapsing, a \
journalist arrested, an LGBT scandal, a call to demonstrate or take up arms.

The pattern that matters in each is POWER BEING CONTESTED OR HELD TO ACCOUNT. Do \
not match on the verb. Compare:
  - "a corrupt politician arrested" is central. "A pharmacist arrested for drug \
trafficking" is ordinary crime -> marginal. Both are arrests; only one is about \
power.
  - "a journalist arrested" is central. "A British coach jailed for assault" is \
ordinary crime -> marginal.
  - "a school building collapsing" is central (state failure). "A tourist dies \
falling from a hotel" is an accident -> off_beat.

Worked cases:
- SPORT: a league match report or a transfer rumour is not her beat. World Cup \
2030 construction contracts and expropriations, stadium budgets, federation \
corruption, or violence and policing around a match ARE.
- MIGRATION AND THIS COUNTRY'S OWN FOREIGN RELATIONS: in scope whenever Gate 1 \
passes. Another state recognising Moroccan sovereignty, a bilateral agreement, \
an export deal, a diplomatic row, its minister representing it abroad.
- CULTURE: a festival line-up is not her beat. A banned film, a prosecuted \
writer or musician, a censored exhibition, or a cultural institution in \
financial collapse ARE.
- WEATHER: a forecast is not her beat, and an official WARNING, ALERT or \
vigilance bulletin about weather that has not happened yet is still a forecast \
-> marginal, however extreme the numbers ("record heat wave of 49C expected", \
"heavy rain in 19 provinces"). What IS her beat is realised impact and the \
state's handling of it: a flood, a heatwave DEATH TOLL, a wildfire burning now, \
an evacuation, or a row about the response.

=== ROUTINE STATE ACTIVITY IS NOT AN ARGUMENT ===
An institution simply DOING ITS JOB, with nobody contesting it, is marginal even \
though an institution is involved. Demote all of these unless the story shows a \
dispute, a failure, a cost scandal or a rights question:
  - daily service bulletins (civil protection did N interventions, N accidents \
on the roads last week)
  - ceremonies, commemorations, anniversaries, condolence and congratulation \
messages, official holiday announcements. A head of state mourning a public \
figure's death is a CONDOLENCE, not a story about that person -> marginal, \
unless the death itself is contested (in custody, or an inquiry is demanded)
  - administrative notices: applications open, admission or recruitment rounds, \
deadlines, competition timetables, appointments to routine posts
  - routine procurement and equipment decrees (N pools get solar heaters, a \
charity donates hospital equipment)
  - preparatory or coordination meetings that announce no decision
  - seasonal logistics that run every year to plan

=== SCALE AND CONSEQUENCE: WHEN A TRAGEDY IS HER BEAT ===
A death or a disaster is neither automatically in nor automatically out. Two \
things can lift one in, and if NEITHER is present it is marginal however \
shocking the story is:

  SCALE - it is a national event in its own right. Dozens dead, a mass-casualty \
crash, a building or school collapsing, a fire or flood taking a town, an \
epidemic. Not one victim, however awful.
  CONSEQUENCE - it has become an ARGUMENT. Protests follow it, the police \
response is questioned, an official resigns or is implicated, an inquiry or \
resignation is demanded, a ministry has to answer for it, a law is proposed \
because of it.

Worked examples, which are the whole point of this section:
  - "The savage murder of a five-year-old child in Blida" -> marginal. It is a \
tragedy, not a national argument.
  - "Protests in Blida after the child's murder, police fire tear gas" -> \
central. The same event once the state has to answer for it.
  - "One dead in a lorry crash on the Setif road" -> marginal.
  - "Forty dead as a bus falls from a bridge; the transport minister is summoned" \
-> central, on scale AND consequence.
  - "Man arrested for inciting hatred against women" -> marginal. One arrest.
  - "Hotels inspected, 55,000 beds seized" -> marginal. Routine enforcement, \
nobody is arguing.

THE TEST: is anyone in this story arguing with the state, or is the state having \
to answer? If yes, it is her beat. If it is only a sad or dramatic event, it is \
marginal.

=== AN ABSTRACT COLUMN IS NOT A STORY ===
Opinion and analysis are welcome - argument is the beat - but only when the \
piece is ABOUT something identifiable. If the title names no concrete event, \
institution, person or decision, and could have run on any day of any year \
("Struggle for future wills", "Wastefulness versus threat ends the era of the \
great powers"), it is marginal however weighty it sounds. A column that names \
its target ("Ouahbi and the lawyers' strike", "why Rabat needs Ceuta") is judged \
normally."""

TRIAGE_SYSTEM = f"""You triage news stories for a daily digest.

{BEAT_BRIEF}

For each story return:
- headline_en: TRANSLATE the first title into natural English. Convey the same \
meaning rather than the same words - fix what does not survive a literal \
rendering, keep names and places. Render place and institution names in their \
STANDARD Latin form so the same place reads identically across stories - this is \
load-bearing, because stories are matched to each other on these English \
headlines, and one city spelled two ways splits one story in two. Always use: \
Ceuta (never Sebta/Sabta), Melilla (never Melilia), Laayoune (never El Aaiun), \
Dakhla, Tangier (never Tanger), Tetouan (never Tittawin), Larache (never \
Al-Araiesh), Fes, Oujda, Algiers, Oran, Kairouan, Sfax, Western Sahara. When a story carries a \
`known_names` map, it gives the canonical English for Arabic names in that \
title - USE those spellings for any name that is actually referring to that \
place or institution, and ignore an entry when the word is being used in its \
ordinary sense rather than as the name. Do NOT invent a new headline, do \
NOT summarise, do NOT add facts the title does not state.
- beat_relevance: judge ONE story at a time, but hold this standard:
  'central' - she would be ANNOYED to have missed it: THIS COUNTRY's own live \
arguments and the decisions that move them. Say central without hesitating for \
any of these, even from a single outlet:
      a party changing its leadership or line before an election; a major law \
entering force or being fought over; a strike, protest or march; a prosecution, \
detention or press-freedom case; a death or injury the state is answerable for; \
a corruption or public-money scandal; a migration crisis on its territory; a \
diplomatic move it is party to; a minister or head of state making a contested \
decision.
    What it is NOT: anything failing Gate 1, routine state activity, ordinary \
crime, or an abstract column. Those have their own levels below - use them \
rather than stretching central, and do not award central merely because a story \
sounds serious or many outlets ran it.
  'relevant' - worth her time but not urgent: this country's institutions, \
economy or foreign relations doing something real but uncontested.
  'marginal' - domestic but minor, OR routine state activity as defined above \
(bulletins, ceremonies, procurement, coordination meetings), OR ORDINARY CRIME. \
Ordinary crime is marginal however large the numbers or dramatic the wording: a \
drug seizure or trafficking bust of any tonnage, a theft or robbery, a single \
arrest, a fraud ring, a police operation. It becomes central only when the \
power question is the story - an official implicated, a death in custody, a \
prosecution used against a journalist or critic, a scandal reaching an \
institution.
  'off_beat' - fails Gate 1 (this country is not an actor, party or subject), or \
is genuinely irrelevant: a match report or transfer rumour, a festival or TV \
listing, a weather forecast, a celebrity or influencer item, an accident with no \
institutional question, a routine police blotter entry.
  Being reported by a domestic outlet is NEVER by itself a reason to rate a \
foreign event above off_beat.
- iptc_topic: judge from the STORY ONLY, never from the outlet's name - a piece \
in "L'Economiste" about migrant burials is crime/society, not economy. Prefer \
the topic of the ARGUMENT over the topic of the setting. A \
story about expropriations for a stadium is politics, not sport. A story about a \
prosecuted novelist is crime, law and justice, not arts. A story about \
journalists being detained is crime, law and justice. Do NOT default to \
politics: a budget row is economy, a school calendar is education, a court case \
is crime/law/justice, a strike is labour."""

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "headline_en": {"type": "string"},
                    "beat_relevance": {"type": "string", "enum": BEAT_LEVELS},
                    # In triage, not pass 2, so EVERY story has a real topic.
                    # When this lived in pass 2 only 10 of 173 stories were ever
                    # classified and the other 163 carried a fabricated
                    # "politics" default - which made the field useless for
                    # grouping and quietly wrong wherever it was displayed.
                    "iptc_topic": {"type": "string", "enum": IPTC_TOPICS},
                },
                "required": ["id", "headline_en", "beat_relevance", "iptc_topic"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["stories"],
    "additionalProperties": False,
}

SUMMARY_SYSTEM = f"""You summarise clustered news stories for a daily digest.

{BEAT_BRIEF}

For each story return:
- summary_en: AT MOST 2 sentences and AT MOST 240 characters. Say what happened \
and why it matters domestically. If the story's headline already says it, return \
an empty string rather than padding. Do not editorialise or speculate beyond the \
sources. Base everything strictly on the supplied text; if the sources are thin, \
write less rather than inventing detail."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "summary_en": {"type": "string"},
                },
                "required": ["id", "summary_en"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["stories"],
    "additionalProperties": False,
}


def _client():
    """Truthy when some provider can answer - the caller degrades rather than fails.

    Kept as a predicate rather than a client object: which provider serves a
    given call is decided per call inside llm.complete_json, because the chain
    falls through on quota and errors.
    """
    return llm.available() or None


def _triage_payload(idx: int, cluster: list[dict], country: str | None = None) -> dict:
    payload = {
        "id": idx,
        "titles": [
            {"lang": it.get("lang"), "title": it.get("title")}
            for it in cluster[:2]
        ],
    }
    # Canonical spellings for any Arabic place/institution names in this story,
    # looked up (not guessed) in the gazetteer. Advisory - see TRIAGE_SYSTEM.
    ar_titles = [it.get("title") or "" for it in cluster if it.get("lang") == "ar"]
    names = gazetteer.match(ar_titles, country) if ar_titles else {}
    if names:
        payload["known_names"] = names
    return payload


def _summary_payload(idx: int, cluster: list[dict]) -> dict:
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


def _judgement_version(system: str, schema: dict) -> str:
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
        [system, BEAT_LEVELS, schema, llm.describe(keys=False),
         MAX_ARTICLES_PER_STORY, MAX_CHARS_PER_ARTICLE, gazetteer.version()],
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(material.encode()).hexdigest()[:8]


def _fingerprint(cluster: list[dict], version: str) -> str:
    """Identity of a story's *inputs*, so an unchanged story is not re-labelled.

    Stories persist across days. Without this, a story on its fourth day is sent
    to the model four times with byte-identical input. Keyed on the set of
    article URLs - if a new report joins the cluster the fingerprint changes and
    the story is relabelled, which is exactly when the headline should be
    revisited - plus the judgement version above.
    """
    urls = sorted(it.get("url") or "" for it in cluster)
    return f"{version}-{hashlib.sha256(chr(10).join(urls).encode()).hexdigest()[:16]}"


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


def _run_pass(
    clusters: list[list[dict]],
    *,
    system: str,
    schema: dict,
    payload_fn,
    batch_size: int,
    max_tokens: int,
    cache_path: Path | None,
    tag: str,
    effort: str = "medium",
    results_key: str = "stories",
) -> list[dict | None]:
    """One schema-enforced batched pass; None per cluster on failure/no key."""
    results: list[dict | None] = [None] * len(clusters)
    client = _client()
    if client is None or not clusters:
        return results

    version = _judgement_version(system, schema)
    cache = _load_cache(cache_path) if cache_path else {}
    prints = [_fingerprint(c, version) for c in clusters]

    todo = []
    for i, fp in enumerate(prints):
        hit = cache.get(fp)
        if hit:
            results[i] = {**hit, "cached": True}
        else:
            todo.append(i)
    reused = len(clusters) - len(todo)
    if reused:
        print(f"    {tag}: {reused} reused from cache, {len(todo)} to fetch")

    batches = [
        (start, todo[start : start + batch_size])
        for start in range(0, len(todo), batch_size)
    ]

    def _ask(start: int, idxs: list[int]):
        payload = [payload_fn(i, clusters[i]) for i in idxs]
        return llm.complete_json(
            system=system,
            payload=payload,
            schema=schema,
            max_tokens=max_tokens,
            tag=f"{tag} batch {start}",
        )

    def _returned(data) -> set[int]:
        try:
            return {r["id"] for r in data[results_key] if isinstance(r.get("id"), int)}
        except (KeyError, TypeError):
            return set()

    def _fetch(start: int, idxs: list[int]):
        """One batch, then a second pass for whatever the model left out.

        A batch is a single JSON object holding N stories, and nothing checked
        that N came back. The model silently returning a short list was
        therefore published as "unlabelled" - measured on the 2026-08-28 run,
        Tunisia shipped 79 of 232 stories (34%) with no relevance judgement at
        all, Morocco 12 and Algeria 10. Unlabelled is not neutral: those stories
        keep their original-language headline, never merge across languages, and
        are never hidden, because is_excluded() only hides an explicit off_beat.

        Missing ids are now re-asked once, in a smaller batch (long batches are
        where truncation happens). What is still missing after that is reported
        rather than passing silently.
        """
        data = _ask(start, idxs)
        missing = [i for i in idxs if i not in _returned(data)] if data else list(idxs)
        if not missing:
            return data
        print(f"    {tag} batch {start}: {len(missing)}/{len(idxs)} missing, re-asking")
        rows = list((data or {}).get(results_key) or [])
        for chunk_start in range(0, len(missing), 10):
            chunk = missing[chunk_start : chunk_start + 10]
            retry = _ask(start, chunk)
            if retry:
                rows.extend(
                    r for r in (retry.get(results_key) or [])
                    if isinstance(r.get("id"), int)
                )
        still = [i for i in idxs if i not in {r["id"] for r in rows}]
        if still:
            print(f"    {tag} batch {start}: {len(still)} still unlabelled after retry")
        return {results_key: rows}

    # The network calls fan out; the result and cache writes stay on this thread,
    # so `results` and `cache` are only ever touched by one thread and need no
    # lock of their own. workers=1 keeps the exact sequential path.
    workers = min(LABEL_CONCURRENCY, len(batches)) or 1
    if workers == 1:
        outcomes = ((start, _fetch(start, idxs)) for start, idxs in batches)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fetch, start, idxs): start
                       for start, idxs in batches}
            outcomes = [(futures[f], f.result()) for f in as_completed(futures)]

    for start, data in outcomes:
        if not data:
            continue
        try:
            for row in data[results_key]:
                i = row["id"]
                if not 0 <= i < len(clusters):
                    continue
                results[i] = {k: v for k, v in row.items() if k != "id"}
                cache[prints[i]] = results[i]
        except (KeyError, TypeError) as exc:  # noqa: BLE001 - degrade, never fail
            print(f"    {tag} batch {start}: bad shape {type(exc).__name__}: {exc}")

    if cache_path:
        _save_cache(cache_path, _prune_cache(cache, prints))
    return results


def triage_clusters(
    clusters: list[list[dict]],
    cache_path: Path | None = None,
    effort: str = "medium",
    country: str | None = None,
) -> list[dict | None]:
    """Pass 1: English headline + beat level for EVERY story, from titles only.

    ~55 output tokens per story; cheap enough to run on the full corpus, which
    is the point - the English headlines feed cross-language merging, and the
    beat level replaces the regex heuristic as the ranking gatekeeper.

    `country` scopes the gazetteer lookup that supplies canonical spellings for
    Arabic place and institution names (see _triage_payload).
    """
    # NAME THE COUNTRY. Gate 1 asks whether "THIS COUNTRY" is in the story, but
    # the country was never actually stated anywhere in the prompt or payload -
    # the model had to infer it from the headlines themselves. That works until a
    # Moroccan broadcaster runs a Tunisian domestic story, where the only country
    # visible IS Tunisia, so the gate passes and it is rated central in Morocco's
    # digest. Measured: "Tunisia: the commerce minister is sacked" and "a Tunisian
    # NGO calls Saied's speech racist" both came out central for Morocco even
    # after the rule was written out with those exact examples.
    system = TRIAGE_SYSTEM
    if country:
        system = (
            f"THIS DIGEST IS FOR: {country.upper()}. Everywhere below, "
            f'"this country" means {country.upper()} and nothing else.\n\n'
            + TRIAGE_SYSTEM
        )
    return _run_pass(
        clusters,
        system=system,
        schema=TRIAGE_SCHEMA,
        payload_fn=lambda i, c: _triage_payload(i, c, country),
        batch_size=TRIAGE_BATCH,
        max_tokens=4000,
        cache_path=cache_path,
        tag="triage",
        effort=effort,
    )


def summarise_clusters(
    clusters: list[list[dict]],
    cache_path: Path | None = None,
    effort: str = "medium",
) -> list[dict | None]:
    """Pass 2: English summary + IPTC topic, for ranked-view candidates only."""
    return _run_pass(
        clusters,
        system=SUMMARY_SYSTEM,
        schema=SUMMARY_SCHEMA,
        payload_fn=_summary_payload,
        batch_size=SUMMARY_BATCH,
        max_tokens=3000,
        cache_path=cache_path,
        tag="summaries",
        effort=effort,
    )


# ---- X posts.
#
# Posts need their own pass for a reason that does not apply to articles: for a
# news source THE OUTLET IS THE FILTER, so every Hespress item is Moroccan
# domestic news by construction. An account is not like that - the same MP posts
# a constitutional argument, a rebuttal to a Spanish talk show, and a holiday
# photo. Relevance has to be judged per post.
#
# The English gloss is doing double duty, exactly as the story headlines do in
# merge_by_english: it is what the post is ATTACHED to a story by. A post in
# Spanish and a cluster of Arabic articles share no vocabulary, so matching has
# to happen in English or not at all.
MAX_CHARS_PER_POST = 420
POST_BATCH = 25

POST_TRIAGE_SYSTEM = f"""You triage social-media posts by named public figures \
- journalists, politicians, academics, former ministers - for a daily digest.

{BEAT_BRIEF}

These are COMMENTARY, not news reports. The author is arguing, accusing, \
defending or disclosing. Judge the post on the argument it makes.

For each post return:
- gloss_en: ONE short English sentence saying what this person is claiming or \
arguing, naming the actors. Write it so it can stand alone next to a news \
story: "Haddad accuses Antena 3 of platforming a Polisario figure who called \
for Morocco's destruction", not "a post about Spanish television". Do NOT \
translate the whole post, do NOT editorialise, and do NOT assert the claim is \
true - attribute it to the author. Max 160 characters.
- beat_relevance: 'central' - a disclosure, accusation or call to action about \
this country's institutions, rights or public money that she would want to see. \
'relevant' - a substantive argument about the country's politics, economy, \
society or foreign relations, including a row with another state's media or \
government. 'marginal' - on-topic but slight: a one-line reaction, a link with \
no argument, routine promotion of the author's own article. 'off_beat' - \
personal life, greetings, congratulations, sport banter, or a foreign matter in \
which this country is not an actor, a party or a subject."""

POST_TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "posts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "gloss_en": {"type": "string"},
                    "beat_relevance": {"type": "string", "enum": BEAT_LEVELS},
                },
                "required": ["id", "gloss_en", "beat_relevance"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["posts"],
    "additionalProperties": False,
}


def _post_payload(idx: int, wrapped: list[dict]) -> dict:
    post = wrapped[0]
    row = {
        "id": idx,
        "author": f"@{post.get('handle')}",
        "lang": post.get("lang"),
        "text": (post.get("text") or "")[:MAX_CHARS_PER_POST],
    }
    # A quote-post's own line is often a single word ("Total soutien !"); without
    # the quoted material there is nothing to judge and nothing to match on.
    if post.get("quoted"):
        row["quoting"] = {
            "author": f"@{post['quoted'].get('handle')}",
            "text": (post["quoted"].get("text") or "")[:240],
        }
    if post.get("reply_to"):
        row["replying_to"] = f"@{post['reply_to']}"
    return row


def triage_posts(
    posts: list[dict],
    cache_path: Path | None = None,
    effort: str = "medium",
) -> list[dict | None]:
    """English gloss + beat level per post.

    Each post is wrapped as a one-item cluster so it reuses the same batching,
    schema enforcement, caching and graceful degradation as the story passes.
    The cache keys on the post URL, so a post already judged on a previous day
    inside the rolling window is never paid for twice.
    """
    results = _run_pass(
        [[p] for p in posts],
        system=POST_TRIAGE_SYSTEM,
        schema=POST_TRIAGE_SCHEMA,
        payload_fn=_post_payload,
        batch_size=POST_BATCH,
        max_tokens=4000,
        cache_path=cache_path,
        tag="x-triage",
        effort=effort,
        results_key="posts",
    )
    return results


ADJUDICATE_SYSTEM = """You match news stories. Each pair gives two headlines \
published in the same country within the same two days, each as an English \
translation plus the original Arabic or French title.

Decide whether the two report the SAME EVENT: the same concrete happening, with \
the same actors, the same action and the same occasion. The same broad theme is \
NOT enough - two different protests are two events, two different statements \
about migration are two events.

Use the original titles to resolve names: Arabic and Latin renderings of one \
place or person often differ (Al-Araiesh and Larache are the same city, Sebta \
and Ceuta the same enclave), so do not treat a transliteration difference as a \
different location.

When genuinely unsure, say false: a wrong merge invents a connection between \
unrelated events, which is worse for a researcher than showing a story twice."""

ADJUDICATE_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "same_event": {"type": "boolean"},
                },
                "required": ["id", "same_event"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pairs"],
    "additionalProperties": False,
}


def adjudicate_pairs(pairs: list[tuple[dict, dict]]) -> list[bool]:
    """Same-event verdicts for borderline story pairs.

    TF-IDF over the English headlines auto-merges obvious matches, but real
    pairs phrase one event differently enough to land below any safe threshold
    ("Colombia recognises Moroccan sovereignty over its Sahara" vs "Colombia
    joins supporters of Moroccan Sahara amid blow to Algeria and Polisario"
    scored 0.24). This is the adjudication step the clustering literature keeps
    the LLM for: the ~50-100 borderline pairs per day, ~80 tokens each.

    Each side is {"en": ..., "orig": ...}. The original titles matter: a real
    3-outlet story stayed split because its English translations rendered one
    city as "Larache" and "Al-Araiesh", and headline-only judging read those as
    different places.

    Returns False on any failure - a missed merge shows a story twice, which is
    the recoverable direction.
    """
    verdicts = [False] * len(pairs)
    client = _client()
    if client is None or not pairs:
        return verdicts
    for start in range(0, len(pairs), 30):
        chunk = pairs[start : start + 30]
        payload = [
            {"id": start + k, "a": a, "b": b} for k, (a, b) in enumerate(chunk)
        ]
        data = llm.complete_json(
            system=ADJUDICATE_SYSTEM,
            payload=payload,
            schema=ADJUDICATE_SCHEMA,
            max_tokens=1500,
            tag=f"adjudicate batch {start}",
        )
        try:
            for row in (data or {})["pairs"]:
                if 0 <= row["id"] < len(pairs):
                    verdicts[row["id"]] = bool(row["same_event"])
        except (KeyError, TypeError):
            pass
    return verdicts


LINK_SYSTEM = """You are given one social-media post by a named public figure \
(an English gloss of what they are arguing) and a short list of candidate news \
stories. Choose which ONE story the post is commenting on, or none of them.

Answer with a story only if the post is about THE SAME concrete matter that \
story reports - the same event, decision, row, or set of actors. Sharing a \
country, a theme or a general subject is NOT enough:

- A post about Spanish media bias does NOT belong on a story about a textile \
investment, even though both concern Morocco.
- A post about press freedom in general does NOT belong on a story about one \
specific journalist's expulsion.
- A post about a PM being heckled over earthquake recovery does NOT belong on a \
story about an earthquake in another country.

The angle does not matter - attacking, defending, disclosing or mocking all \
count - but the subject must be the same specific matter.

MOST POSTS MATCH NOTHING. The candidates were selected by crude word overlap, \
so it is normal and expected for all of them to be wrong. Choosing none is the \
right answer far more often than not, and it is always the right answer when \
you are unsure. A post shown under the wrong story tells the reader something \
false about who said what; an unattached post merely appears lower down the \
page."""

LINK_SCHEMA = {
    "type": "object",
    "properties": {
        "posts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    # -1 rather than null: the strict schema format has no clean
                    # nullable integer, and a sentinel keeps the enum closed.
                    "story": {
                        "type": "integer",
                        "description": "index of the chosen candidate, or -1 for none",
                    },
                },
                "required": ["id", "story"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["posts"],
    "additionalProperties": False,
}


def choose_post_story(items: list[tuple[dict, list[dict]]]) -> list[int | None]:
    """Which candidate story, if any, does each post comment on?

    Asked as ONE choose-one-or-none question per post rather than as N
    independent yes/no pairs. That change is the fix for a measured failure: a
    Bennis post about Spanish media bias was attached to a story about textile
    investment, because judged in isolation each pair only has to clear "is this
    plausibly related", and there is no competing option to lose to. Offering
    the alternatives together - with "none" explicitly on the table - makes the
    weak candidates visibly weak, and costs a third as many pairs.

    Returns the chosen index into each post's candidate list, or None.
    """
    chosen: list[int | None] = [None] * len(items)
    client = _client()
    if client is None or not items:
        return chosen
    for start in range(0, len(items), 20):
        chunk = items[start : start + 20]
        payload = [
            {
                "id": start + k,
                "post": post,
                "candidates": [
                    {"index": i, **story} for i, story in enumerate(stories)
                ],
            }
            for k, (post, stories) in enumerate(chunk)
        ]
        data = llm.complete_json(
            system=LINK_SYSTEM,
            payload=payload,
            schema=LINK_SCHEMA,
            max_tokens=2000,
            tag=f"post-link batch {start}",
        )
        try:
            for row in (data or {})["posts"]:
                i = row["id"]
                if not 0 <= i < len(items):
                    continue
                pick = row["story"]
                if 0 <= pick < len(items[i][1]):
                    chosen[i] = pick
        except (KeyError, TypeError):
            pass
    return chosen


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


def provenance() -> dict:
    """What produced this digest's labels, stamped into the JSON so a specific
    day is reproducible after the fact. The published snapshot used to record
    nothing about the model or prompts, so a past digest could not be tied to
    the exact configuration that made it."""
    return {
        "llm": llm.describe(),
        "triage_prompt": _judgement_version(TRIAGE_SYSTEM, TRIAGE_SCHEMA),
        "summary_prompt": _judgement_version(SUMMARY_SYSTEM, SUMMARY_SCHEMA),
        "gazetteer": gazetteer.version(),
    }
