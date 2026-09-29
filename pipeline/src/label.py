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
{COUNTRY} ("what the neighbour's new border policy means for us", in a {DEMONYM} \
paper) is part of {COUNTRY}'s own discourse -> at most 'relevant', NEVER 'central'.

That exception does NOT cover a neighbour's INTERNAL news reported straight. \
"Senegal: the commerce minister is sacked" or "a Senegalese NGO calls the \
president's speech racist", carried by a {DEMONYM} broadcaster, are another \
country's domestic stories in which {COUNTRY} is neither actor, party nor \
subject -> off_beat. The same holds for every neighbour: the Maghreb being one \
region is NOT a connection; ask only whether {COUNTRY} is in the event. \
Likewise a foreign outlet's view of a third country ("An Austrian magazine \
criticises Turkey's government", in a {DEMONYM} paper) -> off_beat.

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
- SPORT: a league match report or a transfer rumour is not her beat. Tournament \
construction contracts and expropriations, stadium budgets, federation \
corruption, or violence and policing around a match ARE.
- MIGRATION AND THIS COUNTRY'S OWN FOREIGN RELATIONS: in scope whenever Gate 1 \
passes. Another state changing its position toward {COUNTRY}, a bilateral \
agreement, an export deal, a diplomatic row, its minister representing it abroad.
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
its target ("the justice minister and the lawyers' strike", "why the new port \
matters") is judged normally."""


def beat_brief(country: str | None, cfg: dict | None = None) -> str:
    """BEAT_BRIEF rendered for one digest. Its examples used to be written from
    Morocco ("another state recognising Moroccan sovereignty", "carried by a
    Moroccan broadcaster") and went to every country's summary and X passes."""
    cfg = cfg or {}
    name = cfg.get("display_name") or (country or "this country").capitalize()
    return (BEAT_BRIEF.replace("{DEMONYM}", cfg.get("demonym") or name)
            .replace("{COUNTRY}", name))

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

SUMMARY_TEMPLATE = """You summarise clustered news stories for a daily digest.

{BEAT_BRIEF}

For each story return:
- summary_en: AT MOST 2 sentences and AT MOST 240 characters. Say what happened \
and why it matters domestically. If the story's headline already says it, return \
an empty string rather than padding. Do not editorialise or speculate beyond the \
sources. Base everything strictly on the supplied text; if the sources are thin, \
write less rather than inventing detail. Never write the classification words \
central, relevant, marginal or off_beat - they are for you, not the reader."""


# The summary prompt carries BEAT_BRIEF, which is written in the label
# vocabulary, and Qwen3-32B sometimes signs off with it: 8 Tunisian summaries on
# 29/09 ended ". Central" or ".Off_beat", on the page. The reader never sees
# labels (Tonio, 2026-09-29), so a trailing label word after a sentence end is
# cut in code, whatever the prompt says.
_LABEL_TAIL = re.compile(
    r"(?<=[.!?])\s*[\(\[]?(central|relevant|marginal|off[_ -]?beat)[\)\]]?\.?\s*$",
    re.IGNORECASE,
)


def strip_label_words(text: str) -> str:
    return _LABEL_TAIL.sub("", text or "").rstrip()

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


def _triage_payload(
    idx: int, cluster: list[dict], country: str | None = None, max_titles: int = 2
) -> dict:
    payload = {
        "id": idx,
        "titles": [
            {"lang": it.get("lang"), "title": it.get("title")}
            for it in cluster[:max_titles]
        ],
    }
    # Canonical spellings for any Arabic place/institution names in this story,
    # looked up (not guessed) in the gazetteer. Advisory - see TRIAGE_TEMPLATE.
    ar_titles = [it.get("title") or "" for it in cluster if it.get("lang") == "ar"]
    # An Arabic copy removed by the translation gate still names the places.
    ar_titles += [t.get("title") or "" for it in cluster
                  for t in it.get("translations") or [] if t.get("lang") == "ar"]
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
    content_keyed: bool = False,
    prefer: list[str] | None = None,
    model: str | None = None,
) -> list[dict | None]:
    """One schema-enforced batched pass; None per cluster on failure/no key.

    `content_keyed`: cache on the exact payload the model would see rather
    than on URLs. Posts need this - their text changes when intake changes
    (a thread gains its missing parts, a quote stops being cut at 280), and a
    URL key would keep serving the gloss of the old, shorter text.
    """
    results: list[dict | None] = [None] * len(clusters)
    client = _client()
    if client is None or not clusters:
        return results

    version = _judgement_version(system, schema)
    if model:
        version += "-" + hashlib.sha256(model.encode()).hexdigest()[:6]
    cache = _load_cache(cache_path) if cache_path else {}
    if content_keyed:
        prints = [
            f"{version}-" + hashlib.sha256(
                json.dumps({**payload_fn(0, c), "id": 0}, sort_keys=True,
                           ensure_ascii=False, default=str).encode()
            ).hexdigest()[:16]
            for c in clusters
        ]
    else:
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
            prefer=prefer,
            model=model,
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
    max_titles: int = 2,
    merged: bool = False,
) -> list[dict | None]:
    """Pass 1: English headline + beat level for EVERY story, from titles only.

    ~55 output tokens per story; cheap enough to run on the full corpus, which
    is the point - the English headlines feed cross-language merging, and
    `central` is the shortlist the ranked view draws from.

    `country` names the digest in the prompt and scopes the gazetteer lookup
    that supplies canonical spellings for Arabic names (see _triage_payload).
    `cfg` is the country's config, for its place list and geographic rule.
    `max_titles` is how many of each story's titles the model sees: 2 for
    ordinary stories, more for the re-headline of merged ones (run.py).
    """
    system = triage_system(country or "this country", cfg)
    if merged:
        # A MERGED story's headline must say what most of its articles report.
        # The single-story instruction ("translate the first title") named the
        # 29/09 Iraq story of the day - 24 articles, mostly the Iranian-flight
        # dispute - after its first title: "Four presidencies stress support
        # for government and rule of law", and the ranker skipped it as a
        # routine statement. Tonio: the title should be what most report.
        old = "- headline_en: translate the first title into natural English"
        assert old in system
        system = system.replace(
            old,
            "- headline_en: these titles are ONE story from several outlets. Write "
            "one English headline stating what MOST of them report - the "
            "development the most titles cover, not simply the first title. Same "
            "facts as the titles, nothing added")
    results = _run_pass(
        clusters,
        system=system,
        schema=TRIAGE_SCHEMA,
        payload_fn=lambda i, c: _triage_payload(i, c, country, max_titles),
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


def summary_system(country: str | None, cfg: dict | None = None) -> str:
    return SUMMARY_TEMPLATE.replace("{BEAT_BRIEF}", beat_brief(country, cfg))


def post_triage_system(country: str | None, cfg: dict | None = None) -> str:
    return POST_TRIAGE_TEMPLATE.replace("{BEAT_BRIEF}", beat_brief(country, cfg))


def summarise_clusters(
    clusters: list[list[dict]],
    cache_path: Path | None = None,
    effort: str = "medium",
    country: str | None = None,
    cfg: dict | None = None,
) -> list[dict | None]:
    """Pass 2: English summary + IPTC topic, for ranked-view candidates only."""
    return _run_pass(
        clusters,
        system=summary_system(country, cfg),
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
# The whole post, thread included. At 420 characters a 14-part thread was
# glossed from its first part and Bennis's explicit endorsement of Bourita was
# cut off (Codex review, 2026-09-26). ~26 posts a day, so this is cheap.
MAX_CHARS_PER_POST = 12000
POST_BATCH = 25
# The gloss is the row the reader sees, and Qwen3-32B kept writing the topic
# instead of the position ("discusses the legal complexities" for a post that
# explicitly backs Bourita) and confused who threatened whom, even with the
# rules below. Qwen3-235B on the same 14 posts (26/09) got positions, actors and
# direction right and read Radi's sarcasm. ~10k tokens a day: ~$0.002.
POST_MODEL = os.getenv("DIGEST_POST_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
POST_PROVIDER = os.getenv("DIGEST_POST_PROVIDER", "deepinfra")

POST_TRIAGE_TEMPLATE = """You triage social-media posts by named public figures \
- journalists, politicians, academics, former ministers - for a daily digest.

{BEAT_BRIEF}

These are COMMENTARY, not news reports. The author is arguing, accusing, \
defending or disclosing. Judge the post on the argument it makes.

For each post return:
- gloss_en: ONE short English sentence saying what this person is claiming or \
arguing, naming the actors. Write it so it can stand alone next to a news \
story: "Benali accuses the interior minister of hiding the protest death toll", \
not "a post about the protests". Do NOT \
translate the whole post, do NOT editorialise, and do NOT assert the claim is \
true - attribute it to the author. Max 160 characters.
  Refer to the author by the name given in `author`. Keep the names of people, \
parties and places exactly as the post writes them. State only what this post \
itself says: no superlatives or comparisons it does not state ("record", \
"first", "increased"), and never a meaning the words do not carry. Give the \
author's POSITION, not the topic ("argues PAM needs coalition partners", not \
"analyses the results"). Check who does what: who acts, who accuses, who is \
accused or threatened, and the direction of any movement (returned FROM where \
TO where). For a thread, give the overall position, not just its opening line. \
For a joke or sarcasm, say that it is one.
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
        "author": f"{post.get('source_name') or ''} (@{post.get('handle')})".strip(),
        "lang": post.get("lang"),
        "text": (post.get("text") or "")[:MAX_CHARS_PER_POST],
    }
    # A quote-post's own line is often a single word ("Total soutien !"); without
    # the quoted material there is nothing to judge and nothing to match on.
    if post.get("quoted"):
        row["quoting"] = {
            "author": f"@{post['quoted'].get('handle')}",
            "text": (post["quoted"].get("text") or "")[:1500],
        }
    if post.get("reply_to"):
        row["replying_to"] = f"@{post['reply_to']}"
    return row


def triage_posts(
    posts: list[dict],
    cache_path: Path | None = None,
    effort: str = "medium",
    country: str | None = None,
    cfg: dict | None = None,
) -> list[dict | None]:
    """English gloss + beat level per post.

    Each post is wrapped as a one-item cluster so it reuses the same batching,
    schema enforcement, caching and graceful degradation as the story passes.
    The cache keys on the post's content, so a post already judged on a
    previous day is never paid for twice, but is judged again if its text
    changed.
    """
    results = _run_pass(
        [[p] for p in posts],
        system=post_triage_system(country, cfg),
        schema=POST_TRIAGE_SCHEMA,
        payload_fn=_post_payload,
        batch_size=POST_BATCH,
        max_tokens=4000,
        cache_path=cache_path,
        tag="x-triage",
        effort=effort,
        results_key="posts",
        content_keyed=True,
        prefer=[POST_PROVIDER],
        model=POST_MODEL,
    )
    return results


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
        "summary_prompt": _judgement_version(summary_system(country, cfg), SUMMARY_SCHEMA),
        "gazetteer": gazetteer.version(),
    }
