"""The overview: what she reads first.

Three steps over the day's shortlist, once per country per run.

WHY THIS EXISTS. The beat level cannot order a page on its own: asked "is this
story central?" one story at a time, the labeller said yes for 88-98 of ~300
stories on 15/09/2026 where two annotators agreed on nine. So `central` is a
high-recall shortlist (label.TRIAGE_TEMPLATE) and the page is decided here.

1. SCREEN. A narrow, small-batch question - what FORMAT is this story? - drops
   only four kinds of filler that kept winning slots: routine numeric bulletins,
   market quotes, proposals with nothing done, and campaign logistics. Anything
   mixed, unclear or unanswered survives. Measured on 15/09: one ranker call
   over all 88 central stories put statistics and forecasts at ranks 6-14 even
   with her brief in the prompt; the same ranker over a reduced pool placed all
   seven agreed must-reads in the top 14. Headline keyword rules achieved that
   reduction on the day they were written and not on unseen days, so the screen
   is a model judgement about format, never a keyword list.
2. RANK. The survivors are ordered by a stronger model that is given her
   editorial brief (label.editorial_brief - the same text triage reads). Before
   15/09 this step had a generic brief and never saw her interests.
3. PAGE. Coverage caps from the country config (Ceuta) apply only here, so the
   ranker - not outlet attention - picks which capped stories survive. Slots the
   caps leave empty are backfilled by a second ranking call before any salience
   fallback, and every slot records where it came from.

EVERY ENTRY IS ONE STORY. Folding "running stories" under one lead put sixteen
election stories under a campaign stop and was removed, not tuned.
"""
from __future__ import annotations

import os
import random
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import freshness
import label
import llm

# One call per country per day decides the front page, so it is worth more than
# the model that bulk-labels 300 stories.
RANK_PREFER = ["anthropic"]
RANK_MODEL = "claude-haiku-4-5"

OVERVIEW_SLOTS = 14
# A token ceiling for the one ranking call, not an editorial cut. It was 30, and
# cutting the shortlist to its top 30 by salience - mostly outlet attention -
# dropped four of seven agreed must-reads on 15/09/2026 before any judgement.
MAX_CANDIDATES = 120
MAX_WHY = 5

# ---- 1. Screen ------------------------------------------------------------

SCREEN_BATCH = 8
# The four formats code may drop. Deliberately NOT "local incident": El Fayek's
# questioning happens in one prison and the battery installation at one site,
# and both are must-reads. Locality is an editorial call the ranker makes.
SCREEN_DROP = (
    "routine_numeric_bulletin",
    "market_quote",
    "proposal_only",
    "campaign_logistics",
)
SCREEN_FORMATS = list(SCREEN_DROP) + ["other", "unclear"]

SCREEN_SYSTEM = """You sort news stories by the FORMAT of what each one \
reports - not by how important it is.

For each story choose one format:
- routine_numeric_bulletin: the whole story is a periodic figure or statistic - \
a monthly deficit, a quarterly index, trade, tourism or production totals, a \
ranking - and nothing was decided or done.
- market_quote: a market movement - a stock exchange close, an exchange rate, a \
bond or Treasury placement, fund assets.
- proposal_only: only a plan, study, draft, pledge, programme, forecast or \
intention; nothing has been adopted or done yet.
- campaign_logistics: election campaigning - candidates, rallies, party lists, \
campaign speeches, turnout commentary, constituency previews. An \
investigation, a court decision or a change to electoral rules is NOT this.
- other: anything else, including every story where something was decided, \
done, enacted, signed, banned, arrested, protested or changed.
- unclear: the headline does not let you tell.

Judge the whole story. A story that mixes one of the first four with an action \
that happened is `other`. When in doubt, choose `other` or `unclear`. Give \
`reason` in at most 10 words and `phrase`: the words of the headline that \
decided it."""

SCREEN_SCHEMA = {
    "type": "object",
    "properties": {
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "format": {"type": "string", "enum": SCREEN_FORMATS},
                    "reason": {"type": "string"},
                    "phrase": {"type": "string"},
                },
                "required": ["id", "format", "reason", "phrase"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["stories"],
    "additionalProperties": False,
}


def _lead_title(story: dict) -> str:
    articles = story.get("articles") or []
    # `is_lead` is a bool in the pipeline and the string "True"/"False" once
    # published, and this runs on both.
    lead = next((a for a in articles if str(a.get("is_lead")).lower() == "true"),
                articles[0] if articles else {})
    return lead.get("title") or ""


def screen_stories(stories: list[dict]) -> dict[str, dict]:
    """{story id: {"format", "reason", "phrase"}} for the stories that got a verdict.

    A story missing from the result - failed batch, malformed row, unknown id -
    was not screened and must survive; callers treat absence as "keep".
    DIGEST_SCREEN_MODEL overrides the model on the first provider of the chain,
    so a cheaper or stronger screen can be compared on identical input.
    """
    if not stories:
        return {}
    override = os.getenv("DIGEST_SCREEN_MODEL")
    prefer = llm.chain()[:1] if override else None
    batches = [stories[i:i + SCREEN_BATCH] for i in range(0, len(stories), SCREEN_BATCH)]

    def one(batch: list[dict]) -> dict[str, dict]:
        local = {f"S{k}": s["id"] for k, s in enumerate(batch)}
        payload = [{"id": sid, "en": s.get("headline_en") or "", "title": _lead_title(s)}
                   for sid, s in zip(local, batch)]
        data = llm.complete_json(
            system=SCREEN_SYSTEM,
            payload=payload,
            schema=SCREEN_SCHEMA,
            max_tokens=2000,
            tag="screen",
            prefer=prefer,
            model=override,
        )
        out: dict[str, dict] = {}
        for row in (data or {}).get("stories", []):
            sid = row.get("id")
            if sid in local and local[sid] not in out and row.get("format") in SCREEN_FORMATS:
                out[local[sid]] = {"format": row["format"],
                                   "reason": (row.get("reason") or "").strip()[:80],
                                   "phrase": (row.get("phrase") or "").strip()[:120]}
        return out

    verdicts: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(label.LABEL_CONCURRENCY, len(batches))) as ex:
        for out in ex.map(one, batches):
            verdicts.update(out)
    return verdicts


# ---- 2. Rank --------------------------------------------------------------

RANK_SYSTEM = """You decide the running order of a daily news digest about \
{COUNTRY}. She has fifteen minutes.

{BRIEF}

Every story below passed that gate once, judged one story at a time, and the \
gate lets far too much through. Now compare the stories against each other and \
order them by what she should read FIRST, applying the brief above strictly: a \
story it says does not deserve the top goes to the bottom of your order, \
however prominent or widely covered it looks. The words `central`, `relevant` \
and `marginal` in the brief are the gate's labels; for you they mean top, not \
top, and bottom.

Rank the stories against each other on:
- consequence: what actually changes for the country because of this;
- whether she would be annoyed to have missed it;
- novelty: something that happened today beats another instalment of a story \
that has been running for days.

A story carried by several newsrooms has been judged important by several \
editors; a story carried by one may be an exclusive or may be filler - weigh it \
by what it says, not by the count alone.

Return the {TOP} stories she should read first, best first, each id once - \
only those {TOP}, not the rest. For the top five give a `why` of at most 12 \
words about that story itself; leave `why` empty for the others."""

# How many the ranker orders. The page shows 14; asking for EVERY candidate made
# Qwen3-235B stop after 32 of 88, and the silent salience fill below its last row
# put statistics back on the page. Ask for a prefix it will actually finish.
RANK_TOP = 20

RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["id", "why"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["order"],
    "additionalProperties": False,
}


def _fold(text: str) -> str:
    """Casefolded, accents stripped: "Sebta" matches "SEBTA" and "Sébta"."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def load_caps(cfg: dict | None) -> list[dict]:
    caps = []
    for c in (cfg or {}).get("overview_caps") or []:
        terms = [_fold(t) for t in (c.get("terms") or []) if str(t).strip()]
        if c.get("name") and terms and int(c.get("max", -1)) >= 0:
            caps.append({"name": c["name"], "max": int(c["max"]), "terms": terms})
    return caps


def cap_hits(story: dict, caps: list[dict]) -> dict[str, str]:
    """{cap name: the term that matched} for this story."""
    text = _fold(f"{story.get('headline_en') or ''} || {_lead_title(story)}")
    hits = {}
    for cap in caps:
        for term in cap["terms"]:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text):
                hits[cap["name"]] = term
                break
    return hits


def rank_model() -> dict:
    """The ranker's provider and model, overridable for evaluation.

    DIGEST_RANK_PROVIDER + DIGEST_RANK_MODEL replace the Haiku preference. Without
    them a machine with no Anthropic key silently ranks on the first provider in
    the chain with DIGEST_LLM_MODEL - which is how Qwen3-235B was tested on
    15/09 - so evaluation should always set them and record the answer.
    """
    provider, model = os.getenv("DIGEST_RANK_PROVIDER"), os.getenv("DIGEST_RANK_MODEL")
    if provider and model:
        return {"prefer": [provider], "model": model}
    return {"prefer": RANK_PREFER, "model": RANK_MODEL}


def rank_system(cfg: dict | None) -> str:
    """The ranking prompt with her interests in it - see label.EDITORIAL_TOP."""
    cfg = cfg or {}
    country = cfg.get("country") or "this country"
    name = cfg.get("display_name") or country.capitalize()
    return (RANK_SYSTEM.replace("{BRIEF}", label.editorial_brief(country, cfg))
            .replace("{TOP}", str(RANK_TOP)).replace("{COUNTRY}", name))


def rank_stories(
    candidates: list[dict],
    sids: dict[str, str],
    system: str = RANK_SYSTEM,
    shuffle_seed: int | None = None,
) -> tuple[list[dict], dict | None, list[str]]:
    """Order candidates. Returns (rows, raw response, notes).

    `candidates` arrive in salience order. Rows are {"id": "S<n>", "why": str,
    "ranked": bool}: first the model's own prefix (ranked=True), then every
    other candidate in salience order (ranked=False), so a caller can tell a
    judged slot from a fallback slot. `why` is kept only on the model's first
    five rows. `shuffle_seed` shuffles the order the model SEES, to measure
    position sensitivity; the salience fallback order is unaffected.
    """
    notes: list[str] = []
    if not candidates:
        return [], None, notes
    shown = list(candidates)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(shown)
    payload = [
        {"id": sids[s["id"]], "en": s["headline_en"],
         # Newsrooms, not feeds: Hespress AR+FR or Shafaq AR+EN are one outlet
         # (Tonio's rule; score.attention_mass already counts this way).
         "outlets": len({a.get("newsroom") or a.get("source_name")
                         for a in s.get("articles") or []}),
         "day_n": s.get("day_n")}
        for s in shown
    ]
    data = llm.complete_json(
        system=system,
        payload=payload,
        schema=RANK_SCHEMA,
        max_tokens=4000,
        tag="rank",
        **rank_model(),
    )
    valid = {p["id"] for p in payload}
    rows, seen = [], set()
    for row in (data or {}).get("order", []):
        i = row.get("id")
        if i not in valid or i in seen:
            continue
        seen.add(i)
        why = (row.get("why") or "").strip()[:80] if len(rows) < MAX_WHY else ""
        rows.append({"id": i, "why": why, "ranked": True})
    wanted = min(RANK_TOP, len(payload))
    if data is None:
        notes.append("ranking unavailable, falling back to salience")
    elif len(rows) < wanted:
        notes.append(f"rank: model ordered only {len(rows)} of the {wanted} asked for")
    rows += [{"id": sids[s["id"]], "why": "", "ranked": False}
             for s in candidates if sids[s["id"]] not in seen]
    return rows, data, notes


def rank_by_vote(
    candidates: list[dict],
    sids: dict[str, str],
    system: str,
    shuffle_seed: int | None = None,
) -> tuple[list[dict], dict | None, list[str]]:
    """DIGEST_RANK_BALLOTS rankings of the same candidates, combined.

    One ballot is rank_stories as is. With more, each ballot sees the
    candidates in a different shuffled order and the model-ranked rows are
    combined by truncated Borda (position 1 of a top-20 earns 20 points,
    position 20 earns 1, an unranked story earns nothing), ties broken by
    salience. Only model-ranked rows vote; the salience tail never does.

    Measured on the 15/09 fixture over frozen survivors: nine single ballots
    placed 4-7 of seven must-reads in the top 14 depending only on input order;
    Borda triplets placed 6, 6, 6. Aggregation steadies the page; it cannot fix
    a preference every ballot shares.
    """
    ballots = max(1, int(os.getenv("DIGEST_RANK_BALLOTS", "1")))
    if ballots == 1:
        return rank_stories(candidates, sids, system, shuffle_seed)
    base = 0 if shuffle_seed is None else shuffle_seed
    seeds = [base * 10 + i + 1 for i in range(ballots)]
    with ThreadPoolExecutor(max_workers=ballots) as ex:
        results = list(ex.map(lambda sd: rank_stories(candidates, sids, system, sd), seeds))

    # A ballot votes only if it is complete. A one-row answer to a top-20
    # request would otherwise hand that story full points from every short
    # ballot and imply the other nineteen belong below it. One retry each.
    need = min(RANK_TOP, len(candidates))

    def complete(res: tuple) -> bool:
        return sum(1 for r in res[0] if r["ranked"]) >= need

    retried = 0
    for i, res in enumerate(results):
        if not complete(res):
            retried += 1
            results[i] = rank_stories(candidates, sids, system, seeds[i] + 100)

    points: dict[str, int] = {}
    why: dict[str, str] = {}
    notes: list[str] = []
    orders: list[list[str]] = []
    valid = 0
    for rows, raw, n in results:
        notes += n
        ranked = [r for r in rows if r["ranked"]]
        if len(ranked) < need:
            continue
        valid += 1
        orders.append([r["id"] for r in ranked[:RANK_TOP]])
        for pos, r in enumerate(ranked[:RANK_TOP]):
            points[r["id"]] = points.get(r["id"], 0) + (RANK_TOP - pos)
            if r["why"] and r["id"] not in why:
                why[r["id"]] = r["why"]
    salience_pos = {sids[s["id"]]: k for k, s in enumerate(candidates)}
    order = sorted(points, key=lambda i: (-points[i], salience_pos[i]))
    rows = [{"id": i, "why": why.get(i, "") if k < MAX_WHY else "", "ranked": True}
            for k, i in enumerate(order)]
    rows += [{"id": sids[s["id"]], "why": "", "ranked": False}
             for s in candidates if sids[s["id"]] not in points]
    notes.append(f"rank: {valid} of {ballots} complete ballot(s) combined by Borda"
                 f"{f', {retried} retried' if retried else ''}"
                 f"{' - DEGRADED ensemble' if valid < ballots else ''}")
    raw = {"ballots": [r[1] for r in results], "orders": orders, "points": points,
           "seeds": seeds, "valid": valid, "retried": retried}
    return rows, (raw if valid else None), notes


# ---- 3. Page --------------------------------------------------------------

def build_order(
    stories: list[dict],
    cfg: dict | None = None,
    slots: int = OVERVIEW_SLOTS,
    shuffle_seed: int | None = None,
    screen: dict[str, dict] | None = None,
    previous: dict | None = None,
    now: datetime | None = None,
) -> tuple[list[dict], dict]:
    """The running order the page renders, plus a report for evaluation.

    Production (run.py) and the evaluation harness (eval_overview.py) both call
    this, so what is measured on a frozen snapshot is the code that ships.
    `screen` reuses saved screen verdicts (the report's "screen") so two ranking
    configurations can be compared on identical survivors.
    """
    caps = load_caps(cfg)
    limit = {c["name"]: c["max"] for c in caps}
    visible = [s for s in stories if not s.get("excluded")]

    def by_salience(xs: list[dict]) -> list[dict]:
        return sorted(xs, key=lambda s: -(s.get("salience") or 0))

    # Only an explicit `central` verdict is a page candidate. Unlabelled stories
    # used to count as central ("unknown is not a negative judgement"), but a
    # failed triage row also keeps its untranslated original headline, and on
    # 27/08 one brought "hospital access road reopened" onto the page. They stay
    # in All headlines and are counted in the report so a triage outage shows.
    central = by_salience([s for s in visible if s.get("beat_relevance") == "central"])
    unlabelled = [s for s in visible if not s.get("labelled") or not s.get("beat_relevance")]
    if unlabelled:
        print(f"       overview: {len(unlabelled)} unlabelled story/stories not eligible "
              "(triage returned no verdict)")
    relevant = by_salience([s for s in visible if s.get("beat_relevance") == "relevant"])
    hits = {s["id"]: cap_hits(s, caps) for s in central + relevant}

    # 1. Screen. Dropped means "not a page candidate" - the story stays in the
    # digest and in All headlines, and is reported so it can be audited.
    verdicts = dict(screen) if screen is not None else screen_stories(central)

    def dropped(s: dict) -> bool:
        # DIGEST_SCREEN_MODE=report keeps every verdict (in the report's
        # "screen") but removes nothing. On the 23/08 and 25/08 held-out days
        # the four drop formats removed 5 of Tonio's 16 must-sees - a royal
        # pardon, an underemployment figure, the Mediator's call for reform -
        # so hard exclusion is suspended until his junk labels show what to cut.
        if os.getenv("DIGEST_SCREEN_MODE", "report") == "report":
            return False
        fmt = (verdicts.get(s["id"]) or {}).get("format")
        if fmt not in SCREEN_DROP:
            return False
        # A bulletin is a figure, so a headline with no figure cannot be one.
        # Qwen-32B called "Lawyers: suspension of professional services
        # continues", "Forensic medicine crippled by shortage" and "IMF: Morocco
        # stands out on budget reforms" routine numeric bulletins on 28/08 -
        # none contains a number. The model's verdict must be consistent with
        # the text before it can remove a story.
        if fmt == "routine_numeric_bulletin":
            return bool(re.search(r"\d", f"{s.get('headline_en') or ''} {_lead_title(s)}"))
        return True

    survivors = [s for s in central if not dropped(s)]
    candidates = survivors[:MAX_CANDIDATES]
    omitted = [{"id": s["id"], "reason": "token ceiling"}
               for s in survivors[MAX_CANDIDATES:]]

    def page_capacity() -> int:
        per = {n: 0 for n in limit}
        free = 0
        for s in candidates:
            if not hits[s["id"]]:
                free += 1
            for n in hits[s["id"]]:
                per[n] += 1
        return free + sum(min(limit[n], per[n]) for n in limit)

    # Quiet day: top up from `relevant`, screened the same way, so the filler
    # the screen removed from central cannot come back through this door.
    topped_up = 0
    if page_capacity() < slots and relevant:
        pool = relevant[: 2 * slots]
        verdicts.update(screen_stories([s for s in pool if s["id"] not in verdicts]))
        for s in pool:
            if page_capacity() >= slots or len(candidates) >= MAX_CANDIDATES:
                break
            if not dropped(s):
                candidates.append(s)
                topped_up += 1

    screened_out = [s for s in central + relevant[: 2 * slots] if dropped(s)]
    formats = Counter(v["format"] for v in verdicts.values())
    unscreened = sum(1 for s in central if s["id"] not in verdicts)
    print(f"[6b/7] overview: {len(central)} central -> screen dropped "
          f"{sum(1 for s in central if dropped(s))} "
          f"({', '.join(f'{n} {f}' for f, n in formats.most_common() if f in SCREEN_DROP) or 'none'})"
          f"{f', {unscreened} unscreened (kept)' if unscreened else ''}"
          f" -> {len(candidates)} candidate(s)"
          f"{f' (+{topped_up} relevant)' if topped_up else ''}")

    # 1b. Freshness (freshness.py; Tonio, 13/10): stories she saw on the
    # previous page with nothing new since, and mostly-old stories few outlets
    # carry, are not ranked. They return below the fresh ones only if the page
    # would otherwise stay short.
    demoted = freshness.demotions(candidates, previous,
                                  now or datetime.now(timezone.utc), cfg)
    all_candidates = candidates
    candidates = [s for s in all_candidates if s["id"] not in demoted]
    if demoted:
        reasons = Counter(r.split(",")[0] for r in demoted.values())
        print(f"       overview: {len(demoted)} kept off the top as not fresh "
              f"({', '.join(f'{n} {r}' for r, n in reasons.most_common())})")

    # 2. Rank.
    system = rank_system(cfg)
    sids = {s["id"]: f"S{k}" for k, s in enumerate(all_candidates)}
    by_sid = {sids[s["id"]]: s for s in all_candidates}
    rows, raw, notes = rank_by_vote(candidates, sids, system, shuffle_seed)

    # 3. Page: model-ranked slots first; if caps leave the page short, ask the
    # model again over what is left; salience fills only after that.
    shown = {name: 0 for name in limit}
    order: list[dict] = []
    used: set[str] = set()
    pushed: set[str] = set()

    def fill(rows_: list[dict], source: str) -> None:
        for row in rows_:
            if len(order) >= slots:
                return
            s = by_sid[row["id"]]
            if s["id"] in used:
                continue
            names = hits[s["id"]]
            if any(shown[n] >= limit[n] for n in names):
                pushed.add(s["id"])
                continue
            for n in names:
                shown[n] += 1
            used.add(s["id"])
            order.append({"label": "", "lead_id": s["id"], "member_ids": [s["id"]],
                          "why": row["why"], "source": source})

    fill([r for r in rows if r["ranked"]], "ranked")
    backfill_raw = None
    if len(order) < slots and raw is not None:
        remaining = [s for s in candidates if s["id"] not in used
                     and not any(shown[n] >= limit[n] for n in hits[s["id"]])]
        if remaining:
            more, backfill_raw, more_notes = rank_stories(remaining, sids, system, shuffle_seed)
            notes += [f"backfill: {n}" for n in more_notes]
            before = len(order)
            fill([r for r in more if r["ranked"]], "backfill")
            if len(order) > before:
                notes.append(f"backfill: {len(order) - before} slot(s) re-ranked after caps")
    if len(order) < slots:
        before = len(order)
        fill([r for r in rows if not r["ranked"]], "salience")
        if len(order) > before:
            notes.append(f"{len(order) - before} slot(s) filled by salience, not judged")
    if len(order) < slots and demoted:
        before = len(order)
        fill([{"id": sids[s["id"]], "why": "", "ranked": False}
              for s in all_candidates if s["id"] in demoted], "not fresh")
        if len(order) > before:
            notes.append(f"{len(order) - before} slot(s) filled with stories kept off "
                         "the top as not fresh - too few fresh ones")

    for name in limit:
        n = sum(1 for i in pushed if name in hits[i] and i not in used)
        if n:
            notes.append(f"cap {name}: {n} story/stories kept below the top {slots}")
    if len(order) < slots and len(order) < len(candidates):
        notes.append(f"only {len(order)} of {slots} slots filled: the caps left "
                     "too few other candidates")
    for n in notes:
        print(f"       overview: {n}")

    report = {
        "central": len(central),
        "unlabelled": [{"id": s["id"], "headline": s.get("headline_en")} for s in unlabelled],
        "screened_out": [
            {"id": s["id"], "headline": s.get("headline_en"), **verdicts[s["id"]]}
            for s in screened_out
        ],
        "unscreened": unscreened,
        "candidates": [
            {"sid": sids[s["id"]], "id": s["id"], "level": s.get("beat_relevance"),
             "caps": hits[s["id"]], "headline": s.get("headline_en"),
             "format": (verdicts.get(s["id"]) or {}).get("format")}
            for s in candidates
        ],
        "omitted": omitted,
        "demoted": [{"id": s["id"], "headline": s.get("headline_en"), "reason": demoted[s["id"]]}
                    for s in all_candidates if s["id"] in demoted],
        "screen": verdicts,
        "rank_config": {**rank_model(), "ballots": int(os.getenv("DIGEST_RANK_BALLOTS", "1")),
                        "screen_model": os.getenv("DIGEST_SCREEN_MODEL") or "chain default",
                        "screen_mode": os.getenv("DIGEST_SCREEN_MODE", "report"),
                        "answered_by": llm.LAST_ANSWER.get("rank"),
                        "screen_answered_by": llm.LAST_ANSWER.get("screen"),
                        "shuffle_seed": shuffle_seed},
        "rank_raw": raw,
        "backfill_raw": backfill_raw,
        "rows": rows,
        "notes": notes,
    }
    return order, report
