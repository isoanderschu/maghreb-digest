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
import re
import time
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

# ---------------------------------------------------------------------------
# TRIAGE (pass 1). Deliberately NOT sharing BEAT_BRIEF with the summary and
# X-post passes any more.
#
# Two things forced the split. First, triage is now a GATE with a different job
# from the other passes: `central` is the shortlist the comparative ranker will
# see, so its definition decides the front page, while the summariser only needs
# to know who the reader is. Second, the shared constant was a trap - editing it
# to fix triage silently changed SUMMARY_SYSTEM and POST_TRIAGE_SYSTEM too.
#
# Measured against the old 2,823-token prompt on a real Morocco day (269 stories
# present in both runs, Qwen3-32B): the old prompt called 100 of them `central`.
# A level 37% of stories share cannot order anything, so the top of the page
# fell through to outlet count - and 241 of 274 stories that day came from a
# single outlet. Hence a gate that shortlists, and a ranking pass on top of it.
#
# {COUNTRY}, {PLACES} and {GEOGRAPHY} are substituted per country. The country
# name is interpolated THROUGHOUT rather than prepended as a header: "this
# country" cost real errors - Tunisian domestic stories came out central in
# Morocco's digest, because the only country visible in the headline was
# Tunisia.
# HER INTERESTS, written once and used by BOTH triage and the overview ranker.
# Until 15/09/2026 they lived only inside the triage prompt, and the ranker that
# chooses the top 14 was given a generic "political scientist" brief - so the
# step that decides the page had never been told that prices, campaign stops,
# local news and quotes do not belong at the top. Keep these the single source.
EDITORIAL_SCOPE = """In scope: decisions by the government, parties or the head of state; laws, \
courts and prosecutions; elections; protest, strike and dissent; censorship or \
detention of journalists, critics and public figures; corruption and public \
money; budget, currency, prices, debt, trade, investment; public services and \
infrastructure when they fail or are disputed; rights; migration whenever \
{COUNTRY} is a party to it; {COUNTRY}'s foreign relations where it is a party - \
agreements, state visits, disputes, recognition; and private conduct where the \
title states a material effect on employment, investment, prices, an essential \
service, a right, a named institution or a live policy dispute.
The subject never decides this, the consequence does: any subject enters scope \
the moment public money, an institution, a right, a political figure or the \
country's economic direction is involved, and leaves it when none are. A person \
or firm belongs here for what their action means for {COUNTRY}, never for their \
fame."""

EDITORIAL_TOP = """Central requires an ACTION THAT HAS HAPPENED, stated in the title, AND a \
material consequence for how the country is governed, its economy, civil or \
political rights, institutional accountability, or a public service many people \
use. Both halves are needed.
Qualifying actions: an identified institution changing a rule or an \
entitlement; committing a stated sum; opening an investigation or \
accountability action over public money or an institution; a prosecution, \
detention or act of censorship; a new conflict, protest or strike; a change in \
{COUNTRY}'s foreign position. A change nobody is arguing about still counts - \
it does not need conflict language.
THE FOLLOWING OVERRIDE THE LIST ABOVE. If a story matches one of these, it is \
NOT central even though it also looks like a qualifying action - a sum named \
inside a pledge is not a sum committed, and a rule named inside a manifesto is \
not a rule changed. Ask who is doing it: an institution with the power to act, \
or someone asking to be given that power?
NOT central, however the title is phrased:
- PRICES. A price moving is never central, whatever the commodity - fuel, gas, \
water, bread, chicken, electricity - and whoever moved it. Prices are \
`relevant`.
- A NUMBER MOVING IS NOT AN ACTION. Exports rising, revenue and deficit totals, \
production, visitor and trade statistics are `relevant` however large.
- A PROPOSAL OR A PLEDGE: a party programme, an electoral manifesto, a \
commitment, a plan, a study, a preparatory step, or a report of any kind - \
including one carrying a budget figure, however large. A party promising to \
spend is campaigning; a ministry releasing the money is acting.
- ELECTION PROCESS: nominations filed, candidacy counts, campaign stages, \
constituency previews, turnout commentary. A change to the electoral law, or an \
integrity investigation, IS central.
- A LAW MERELY BEING PASSED. Enactment alone is not enough; novelty ("for the \
first time") is not enough. A law is central only when the title shows the \
consequence above - a narrow law regulating a small domain is `relevant`.
- WHO SOMEBODY IS. Holding office, or being a public figure, confers nothing. A \
profile, an insinuation or an allegation with no concrete accountability action \
in the title is `relevant` at most.
- A WARNING OR A CRITICISM. An alarm raised by campaigners, an NGO, a union or \
an expert stays `relevant` until an official body acts on it, or the title \
states a failure that is national in scale.
- SOMETHING LOCAL. An event confined to one town, commune, province, school, \
clinic or company is at most `relevant`, and usually `marginal`, however \
serious it is there. A constituency race, a local service failure, a provincial \
inspection, one institution's launch or reorganisation: these are local. Ask \
whether it changes anything for the country, or is only news in that place.
- CRIME, ALWAYS. An arrest, a bribe, a fraud, a trafficking case, an assault, a \
police operation, an impersonation: `marginal`, whatever the detail and however \
shocking. Crime becomes central ONLY when the accused is a nationally known \
figure, a national institution is implicated, or the scale is national. A minor \
official taking a small bribe is not a corruption scandal.
- AN ACCIDENT OR A DEATH, including one abroad involving {DEMONYM} citizens, \
unless the state is being made to answer for it or the casualties are many.
- SOMEBODY SAYING SOMETHING. A quote, an interview line, a complaint or a \
position stated by a politician is not an action. It is central only when the \
title states what was decided or done as a result."""

TRIAGE_TEMPLATE = """You triage news stories for a daily digest about {COUNTRY}, \
read by one person: a political scientist in Germany. She reads to understand \
where {COUNTRY} stands - how it is governed, how its economy is doing, and how \
much freedom its people have. Judge every story on whether it tells her \
something about that. You see titles only: judge on what the title states, \
never on what the story might turn out to be about.

STEP 1 - IS {COUNTRY_UPPER} IN THE EVENT?
Answer `country_in_event` before anything else. It is true only when \
{COUNTRY}'s state, institutions, economy, territory or public debate is part of \
the event itself. A {DEMONYM} outlet reporting a foreign event does not put \
{COUNTRY} in it; neither does a shared language, religion or region, nor a \
person's nationality on its own. A neighbour's internal news is that \
neighbour's story, however close the ties.
If `country_in_event` is false, `beat_relevance` is `off_beat`. Not marginal - \
off_beat, however important that event is elsewhere.
One exception: a title that itself argues what a foreign action means for \
{COUNTRY} is part of {COUNTRY}'s own debate - `relevant` at most, never \
`central`.
{GEOGRAPHY}
STEP 2 - DOES IT BEAR ON HOW {COUNTRY_UPPER} IS RUN OR WHERE IT STANDS?
{SCOPE}

DEFAULT TO MARGINAL, unless the title itself shows one of step 2's elements:
- CRIME AND ENFORCEMENT: a seizure of any size, a trafficking or fraud ring, a \
robbery, a single arrest, a police operation. This is marginal - neither \
central nor relevant - and rises only when an official or institution is \
implicated, someone dies in custody, or a prosecution is aimed at a journalist \
or critic.
- ROUTINE ACTIVITY: service bulletins, ceremonies, condolences, \
commemorations, administrative notices, application and recruitment rounds, \
routine appointments and procurement, meetings announcing no decision, seasonal \
logistics that run every year.
- UNTARGETED OPINION: a column whose title names no concrete event, \
institution, person or decision and could have run on any day of any year. A \
column that names its target is judged normally.
- FORECASTS AND SMALL INCIDENTS: weather that has not happened yet is a \
forecast however extreme the numbers, including an official warning, alert or \
vigilance bulletin; and an individual accident or death. Realised impact is \
different: a flood, a death toll, a fire burning now, an evacuation, or an \
argument about the response.

LEVELS
`central` - THE SHORTLIST. Only these compete for the top of her page; a story \
that is not central is still published, but she will not see it there.
{TOP_RULES}
Where you are torn between central and relevant about something that DID \
happen, choose central: a story she never sees costs her more than one she \
skips. On a normal day roughly one story in eight qualifies.
`relevant` - in scope and worth publishing, but not competing for the top: \
implementation, data, analysis, or limited action, with no decision and no \
material change.
`marginal` - {COUNTRY} is in the event but it is neither central nor relevant. \
The four default classes above land here.
`off_beat` - `country_in_event` is false, OR the story is purely a sport result \
or transfer, entertainment or a listing, or a celebrity item or a public \
figure's private life - a cultural or celebrity obituary included, which is the \
exception to the rule that a death is marginal. Nothing else is off_beat.
A death or disaster is central when it involves mass casualties or \
community-scale disruption, or the state is being made to answer for it.

RETURN, PER STORY
- country_in_event: true or false, judged by step 1 alone.
- headline_en: translate the first title into natural English - same meaning, \
not same words, keep names, do not summarise or add facts. Stories are matched \
to each other on these headlines, so spell places identically every time: \
{PLACES}. Where `known_names` is given, use it, unless that word is being used \
in its ordinary sense and not as a name.
- beat_relevance: one of the four levels.
- iptc_topic: from the story, never the outlet's name; prefer the topic of the \
argument over the topic of the setting. A court case or prosecution is crime, \
law and justice, whoever the defendant is. A strike is labour. A budget dispute \
is economy. A school calendar is education. Do not default to politics."""


def editorial_brief(country: str, cfg: dict | None = None) -> str:
    """Her interests and what belongs at the top, rendered for one country.

    The same EDITORIAL_SCOPE and EDITORIAL_TOP text triage reads, so the ranker
    and the gate cannot disagree about what she wants.
    """
    cfg = cfg or {}
    name = cfg.get("display_name") or (country or "this country").capitalize()
    # The country's own standing context (Western Sahara, the enclaves) lives in
    # config `geography`. Triage read it; the ranker never did, and on 15/09 it
    # left a Polisario accreditation out of the top 14 in six of nine ballots.
    geo = (cfg.get("geography") or "").strip()
    text = (
        "The reader is a political scientist in Germany who follows {COUNTRY}. "
        "She reads to understand where {COUNTRY} stands - how it is governed, how "
        "its economy is doing, and how much freedom its people have.\n\n"
        "WHAT SHE FOLLOWS\n" + EDITORIAL_SCOPE + "\n\n"
        + (f"{{COUNTRY_UPPER}}'S STANDING CONTEXT\n{geo}\n\n" if geo else "")
        + "WHAT DESERVES THE TOP OF HER PAGE\n" + EDITORIAL_TOP
    )
    return (text.replace("{DEMONYM}", cfg.get("demonym") or name)
            .replace("{COUNTRY_UPPER}", name.upper()).replace("{COUNTRY}", name))


def triage_system(country: str, cfg: dict | None = None) -> str:
    """Render the triage prompt for one country.

    `places` and `geography` come from pipeline/config/<country>.yml so one
    template serves all four countries - Kairouan and Sfax were doing nothing in
    a Moroccan digest, and Ceuta needs a rule Tunisia does not.
    """
    cfg = cfg or {}
    name = cfg.get("display_name") or country.capitalize()
    places = ", ".join(cfg.get("places") or []) or "their standard Latin forms"
    geo = (cfg.get("geography") or "").strip()
    return (
        TRIAGE_TEMPLATE
        .replace("{SCOPE}", EDITORIAL_SCOPE)
        .replace("{TOP_RULES}", EDITORIAL_TOP)
        .replace("{GEOGRAPHY}", f"\n{geo}\n" if geo else "")
        .replace("{PLACES}", places)
        .replace("{DEMONYM}", cfg.get("demonym") or name)
        .replace("{COUNTRY_UPPER}", name.upper())
        .replace("{COUNTRY}", name)
    )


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
                    # Rule 1, asked as its own field and BEFORE the level.
                    # Asking only for the final label let the model skip the
                    # country gate silently: on a real Morocco day 37 stories
                    # that were not about Morocco came back `marginal` rather
                    # than `off_beat`, which is the difference between "hidden"
                    # and "can fill a thin day". A boolean makes the gate
                    # visible in the output and enforceable in code below.
                    "country_in_event": {"type": "boolean"},
                    "beat_relevance": {"type": "string", "enum": BEAT_LEVELS},
                    # In triage, not pass 2, so EVERY story has a real topic.
                    # When this lived in pass 2 only 10 of 173 stories were ever
                    # classified and the other 163 carried a fabricated
                    # "politics" default - which made the field useless for
                    # grouping and quietly wrong wherever it was displayed.
                    "iptc_topic": {"type": "string", "enum": IPTC_TOPICS},
                },
                "required": [
                    "id", "headline_en", "country_in_event",
                    "beat_relevance", "iptc_topic",
                ],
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
    # looked up (not guessed) in the gazetteer. Advisory - see TRIAGE_TEMPLATE.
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
    cfg: dict | None = None,
) -> list[dict | None]:
    """Pass 1: English headline + beat level for EVERY story, from titles only.

    ~55 output tokens per story; cheap enough to run on the full corpus, which
    is the point - the English headlines feed cross-language merging, and
    `central` is the shortlist the ranked view draws from.

    `country` names the digest in the prompt and scopes the gazetteer lookup
    that supplies canonical spellings for Arabic names (see _triage_payload).
    `cfg` is the country's config, for its place list and geographic rule.
    """
    system = triage_system(country or "this country", cfg)
    results = _run_pass(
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
    # ENFORCE RULE 1 RATHER THAN HOPE FOR IT. The prompt says a story without
    # this country in it is off_beat and never marginal; the model agrees and
    # then does it anyway. Applied here rather than inside _run_pass so it also
    # covers rows served from cache, and it is idempotent.
    overridden = 0
    for r in results:
        if r and r.get("country_in_event") is False and r.get("beat_relevance") != "off_beat":
            r["beat_relevance"] = "off_beat"
            overridden += 1
    if overridden:
        print(f"       {overridden} story/stories forced to off_beat: "
              f"the model said {country or 'the country'} is not in the event")
    return results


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


ADJUDICATE_BATCH = 15

ADJUDICATE_SYSTEM = """You match news stories. Each pair gives two stories \
published in the same country within the same two days. Each side carries an \
English headline, up to two original Arabic or French titles, and a short \
snippet of the article text.

Decide whether the two report the SAME CONCRETE EVENT - the same actors doing \
the same thing on the same occasion. The same theme is not enough, and neither \
is the same setting: two protests are two events, two statements about \
migration are two events, two stories set in the same city are two events.

Work by comparison, and report what you compared:
- shared_facts: the SPECIFIC things both sides state - a named person or \
institution, a specific decision, a sentence and its length, a figure, a date, \
a named law or case. List at most four.
  A shared PLACE is not a fact for this purpose, and neither is a shared medium \
or channel ("social media", "television", "the press"), a shared topic, or a \
shared country. Those are settings, not events: leave them out even when both \
sides mention them.
- conflict: the single clearest thing the two sides state that CANNOT both be \
true of one event - a different object ("an ammunition sale" against "posts \
about Ceuta"), a different stage ("arrested" against "sentenced"), a different \
occasion, a different actor. Empty string if there is none.
- same_event: your verdict.

Use the original titles to resolve names: Arabic and Latin renderings of one \
place or person often differ (Al-Araiesh and Larache are the same city, Sebta \
and Ceuta the same enclave), so a transliteration difference is not a different \
location.

When genuinely unsure, say false. A wrong merge invents a connection between \
unrelated events and inflates how many newsrooms are seen to have covered one \
story, which is worse for a researcher than showing a story twice."""

ADJUDICATE_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "shared_facts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "conflict": {"type": "string"},
                    "same_event": {"type": "boolean"},
                },
                "required": ["id", "shared_facts", "conflict", "same_event"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pairs"],
    "additionalProperties": False,
}

# Settings a model reaches for when two stories have nothing concrete in common.
# The prompt already says to leave these out of shared_facts; this is the belt to
# that pair of braces, because the failure they caused was expensive.
_GENERIC_FACT = re.compile(
    r"^\W*(the\s+)?("
    r"social media|social networks?|media|press|television|tv|internet|online"
    r"|morocco|moroccan|algeria|algerian|tunisia|tunisian|iraq|iraqi"
    r"|the same (city|country|region|topic|theme)"
    r"|migration|politics|economy|crime|justice|sport"
    r")\W*$",
    re.I,
)


def _merge_evidence_ok(row: dict) -> bool:
    """The gate a `true` verdict has to clear before it becomes a merge.

    A judge that answers yes/no gets to be wrong in one word. Measured failure:
    "A man in Tangier sentenced to one year in prison for his posts about Ceuta"
    was merged with "E-commerce... using social media platforms to promote
    dangerous products" - the bodies share the city of Tangier and the medium,
    and nothing else. That pair scored 0.209 on English TF-IDF, well above the
    0.06 floor, so it reached the judge and the judge said yes.

    So a merge now needs stated evidence: two concrete facts both sides carry,
    and no contradiction. Settings - a city, a country, a medium, a topic - are
    filtered out before counting, because they are exactly what a wrong merge
    has in common.
    """
    if not row.get("same_event"):
        return False
    if (row.get("conflict") or "").strip():
        return False
    facts = [
        f.strip() for f in (row.get("shared_facts") or [])
        if f and f.strip() and not _GENERIC_FACT.match(f.strip())
    ]
    return len(facts) >= 2


def _merge_outcome(row: dict) -> bool | None:
    """Three outcomes, not two - see adjudicate_pairs.

    True   same event, and the evidence gate is cleared.
    False  the judge said these are DIFFERENT events, or stated a conflict.
    None   no usable verdict: the judge said "same" but could not name two
           concrete shared facts. Unproven is not the same as contradicted.
    """
    if _merge_evidence_ok(row):
        return True
    if not row.get("same_event") or (row.get("conflict") or "").strip():
        return False
    return None


def adjudicate_pairs(
    pairs: list[tuple[dict, dict]], phase: str = "initial"
) -> list[bool | None]:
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

    A `true` verdict is not enough on its own: it has to clear
    _merge_evidence_ok, which requires two concrete shared facts and no stated
    contradiction. See that function for the merge this was written to stop.

    Returns one of THREE outcomes per pair: True (same event, evidence gate
    cleared), False (the judge said different events, or stated a conflict),
    None (no usable verdict - a failed or missing call, a truncated batch, or a
    "same" without two concrete shared facts).

    It used to return a bare False for all of the last three, and that was
    fine for merging - a missed merge shows a story twice, the recoverable
    direction - but revalidation read every False as "these two contradict
    each other" and evicted members on it. So a provider hang, which happened
    on 2026-09-23, could split correct stories apart with no evidence at all.
    Callers that only merge treat None like False; revalidation must not.
    """
    verdicts: list[bool | None] = [None] * len(pairs)
    client = _client()
    if client is None or not pairs:
        return verdicts
    # 15, not 30, and a bigger ceiling. The structured verdict is several times
    # the size of the old bare boolean - shared_facts, conflict and same_event
    # per pair - and at 30 pairs against max_tokens=1500 the JSON was truncated
    # mid-string on three batches of a real run. A truncated batch fails safe to
    # "no merge", so the damage was silent: it read as the new gate being strict
    # when it was really the response being cut off.
    #
    # Batches run concurrently: the verdict vector is only consumed after every
    # batch returns, so order carries no meaning, and sequential batches were
    # 10 of the 15 minutes of a CI build. Each worker returns its own verdicts
    # and only ids inside ITS range are accepted - a model echoing another
    # batch's id could otherwise overwrite a verdict depending on which thread
    # finished last.
    def judge(start: int) -> list[tuple[int, bool | None]]:
        chunk = pairs[start : start + ADJUDICATE_BATCH]
        payload = [
            {"id": start + k, "a": a, "b": b} for k, (a, b) in enumerate(chunk)
        ]
        data = llm.complete_json(
            system=ADJUDICATE_SYSTEM,
            payload=payload,
            schema=ADJUDICATE_SCHEMA,
            max_tokens=4000,
            tag=f"adjudicate batch {start}",
        )
        out = []
        try:
            for row in (data or {})["pairs"]:
                if isinstance(row.get("id"), int) and start <= row["id"] < start + len(chunk):
                    out.append((row["id"], _merge_outcome(row)))
        except (KeyError, TypeError, AttributeError):
            pass
        return out

    starts = list(range(0, len(pairs), ADJUDICATE_BATCH))
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(LABEL_CONCURRENCY, len(starts))) as ex:
        for rows in ex.map(judge, starts):
            for i, ok in rows:
                verdicts[i] = ok
    same = sum(v is True for v in verdicts)
    diff = sum(v is False for v in verdicts)
    print(f"       adjudicated ({phase}) {len(pairs)} pair(s) in {len(starts)} batch(es), "
          f"{time.monotonic() - t0:.0f}s: {same} same, {diff} different, "
          f"{len(pairs) - same - diff} no usable verdict")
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


def provenance(country: str | None = None, cfg: dict | None = None) -> dict:
    """What produced this digest's labels, stamped into the JSON so a specific
    day is reproducible after the fact. The published snapshot used to record
    nothing about the model or prompts, so a past digest could not be tied to
    the exact configuration that made it.

    The triage prompt is now rendered per country, so its fingerprint differs
    between digests by design - Morocco carries an enclave rule Tunisia does
    not, and each country carries its own place list."""
    return {
        "llm": llm.describe(),
        "triage_prompt": _judgement_version(
            triage_system(country or "this country", cfg), TRIAGE_SCHEMA
        ),
        "summary_prompt": _judgement_version(SUMMARY_SYSTEM, SUMMARY_SCHEMA),
        "gazetteer": gazetteer.version(),
    }
