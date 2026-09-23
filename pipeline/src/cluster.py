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
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path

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

# Common capitalised words that lead or fill an English headline without naming
# an entity - excluded so they do not count as a shared or a conflicting name.
_EN_TEMPLATE = {
    "earthquake", "magnitude", "strikes", "hits", "region", "islands", "island",
    "south", "north", "east", "west", "new", "breaking", "opinion", "video",
    "the", "a", "an", "of", "in", "on", "at", "and", "or", "to", "for",
}


def _en_name_terms(text: str) -> set[str]:
    """Name-shaped tokens in an English headline: capitalised words (not the very
    first, which is capitalised by sentence case) and multi-digit numbers, minus
    the boilerplate above. These are what individuate the event."""
    words = re.findall(r"[A-Za-zÀ-ɏ]+|\d[\d.,]*", text)
    out: set[str] = set()
    for k, w in enumerate(words):
        if any(c.isdigit() for c in w) and len(re.sub(r"\D", "", w)) >= 1:
            out.add(re.sub(r"[.,]", "", w))
        elif k > 0 and w[:1].isupper() and w.lower() not in _EN_TEMPLATE:
            out.add(w.lower())
    return out


def _en_entities_conflict(a: str, b: str) -> bool:
    """True when two English headlines both name something and share NO name -
    different named entities, so different events. Only decisive when both sides
    actually carry names; a generic headline (empty set) never conflicts."""
    na, nb = _en_name_terms(a), _en_name_terms(b)
    return bool(na and nb and not (na & nb))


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


# Latin-script spellings of one place that outlets genuinely split over. Applied
# ONLY to the text similarity runs on - never to what the reader is shown.
#
# Measured 2026-08-22: French Moroccan titles wrote "Sebta" 9 times and "Ceuta" 8
# for the same city, so TF-IDF scored same-event pairs at 0.000 and the week's
# biggest running story fragmented into a dozen single-outlet stories. Ceuta and
# Melilla are Spanish territory, so the MA/EH GeoNames dumps do not carry them.
_VARIANTS: dict[str, str] | None = None


def _variant_map() -> dict[str, str]:
    global _VARIANTS
    if _VARIANTS is None:
        _VARIANTS = {}
        try:
            import yaml

            path = (
                Path(__file__).parent.parent / "gazetteer" / "place_variants.yml"
            )
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for canon, forms in (cfg.get("canonical") or {}).items():
                for f in forms:
                    _VARIANTS[f.lower()] = canon
        except Exception:  # noqa: BLE001 - normalisation is an optimisation
            _VARIANTS = {}
    return _VARIANTS


def _normalise_places(text: str) -> str:
    """Fold known spelling variants to one key, longest phrase first."""
    variants = _variant_map()
    if not variants or not text:
        return text
    out = text.lower()
    for form in sorted(variants, key=len, reverse=True):
        if form in out:
            out = out.replace(form, variants[form])
    return out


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
    titles = [_normalise_places(it.get("title") or "") for it in items]
    bodies = [
        _normalise_places(it.get("body") or it.get("summary") or "")
        for it in items
    ]

    m_title = _vectorise(titles, lang)
    m_body = _vectorise(bodies, lang)
    if m_title is None:
        return None

    sim = W_TITLE * cosine_similarity(m_title)
    if m_body is None:
        # No member of this language group has any body text - every pair here
        # is title-only. Without this branch the scores keep the W_TITLE factor
        # and nothing ever divides it out, so an identical pair of titles tops
        # out at 0.65 instead of 1.0 and the whole group sits below every
        # threshold in this file. The `m_body is not None` path below already
        # renormalises; this is the same correction for the case where the body
        # matrix could not be built at all. Reachable whenever a language is
        # served entirely by Google News sources, which carry no body.
        return sim / W_TITLE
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


# Live blogs never merge - Tonio's rule, 2026-09-24. A live blog covers a whole
# day at once (turnout, fraud, observers, results), so as a merge candidate it
# is a bridge: union-find would chain every thread it mentions into one story,
# which is exactly the "2026 Legislative Elections - 16 more" folding he
# rejected in September. Measured on the 23/09 fixture: the one wrong
# high-score Jev merge was two live blogs, and four more of the unchecked
# >= 0.9 pairs were a live blog paired with a turnout figure or a poll closing.
#
# Matched narrowly, per Codex: a title that STARTS with the live marker, or a
# URL with a /live/ segment. A broad substring misfires - SNRT's "خط مباشر"
# is a "direct" flight route, Hespress's "التواصل المباشر" is "direct
# communication", and TelQuel's "le live de Hicham Masrar" is an influencer's
# stream. Unrecognised live blogs remain a detection gap, not a policy change.
_LIVE_TITLE = re.compile(
    r"^\s*(?:EN\s+DIRECT|LIVE)\s*[-.:|–—]"
    r"|^\s*(?:بث|تغطية|متابعة)\s+مباشر",
    re.IGNORECASE,
)


def is_live_blog(item: dict) -> bool:
    title = item.get("title") or ""
    if _LIVE_TITLE.search(title):
        return True
    path = urlparse(item.get("url") or "").path.lower()
    segments = [s for s in path.split("/") if s]
    return "live" in segments or any(s.startswith("en-direct") for s in segments)


def cluster_items(items: list[dict]) -> list[list[dict]]:
    """Group items into events. Clusters within language; see module docstring."""
    clusters: list[list[dict]] = []

    by_lang: dict[str, list[dict]] = {}
    for it in items:
        # A live blog is its own story, always: kept and readable, never a
        # member of anything else.
        if is_live_blog(it):
            clusters.append([it])
            continue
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
                # Above STRONG_EDGE the similarity is normally trusted on its own
                # - but a boilerplate headline can clear it while naming a
                # DIFFERENT place. "Un séisme de magnitude 7,2 frappe le sud du
                # Pérou" and "Un séisme de magnitude 5,4 frappe la région de
                # Flores, en Indonésie" are >0.35 alike on the template alone and
                # fused five distinct earthquakes (Peru, Indonesia, Kuriles) into
                # one Tunisia cluster. So even here: if both sides carry
                # name-shaped terms and share NONE, the named entities conflict,
                # which per the module's premise means different events. Veto.
                # Only fires when both sides actually name something - a generic
                # or title-only headline (empty term set) still merges on score.
                elif rare[i] and rare[j] and not (rare[i] & rare[j]):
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
    # Measured 2026-08-22 on all three countries: 103-128 pairs already sat above
    # the 0.10 floor, against a cap of 100 - so the CAP was binding and genuine
    # merge candidates were discarded before the judge ever saw them. Real
    # same-event pairs also land far below 0.10 when two newsrooms share only the
    # place name ("Ceuta: 12 bodies of the mass crossing buried" and "Deceased
    # migrants in Ceuta: first burials begin" score 0.032), which is exactly the
    # semantic call TF-IDF cannot make and the judge can. Both are loosened: the
    # extra pairs cost ~80 tokens each, so 300 pairs is a fraction of a cent a day
    # on the current model, and the judge is instructed to answer false when
    # unsure, so the failure direction is a missed merge rather than a false one.
    adjudicate_floor: float = 0.06,
    adjudicate_cap: int = 300,
    auto_merge: bool = False,
    trace: dict | None = None,
) -> tuple[list[list[dict]], list[dict], int, list[int]]:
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
        and not any(is_live_blog(it) for it in clusters[i])
    ]
    if len(labelled) < 2:
        return clusters, labels, 0, []

    texts = [
        f"{labels[i]['headline_en']} {labels[i].get('summary_en', '')}"
        for i in labelled
    ]
    try:
        matrix = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
    except ValueError:
        return clusters, labels, 0, []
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
            if auto_merge and score >= threshold:
                ca, cb = clusters[labelled[a]], clusters[labelled[b]]
                cross_lang = not (
                    {i.get("lang") for i in ca} & {i.get("lang") for i in cb}
                )
                if cross_lang and not _en_entities_conflict(texts[a], texts[b]):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
                        merges += 1
                    continue
            # NO AUTO-MERGE BAND IN PRODUCTION. Every candidate is judged.
            #
            # There used to be one: a cross-language pair scoring >= 0.42 with no
            # entity conflict merged without any semantic check. It was not what
            # broke - the measured failure came through the judge, not around it -
            # but the band cannot be defended either. TF-IDF over short English
            # headlines is exactly the signal this corpus is documented to fool
            # (x_attach.py: a FALSE pair scored 0.161 against a TRUE pair's 0.145),
            # and "Interior Ministry investigates X" against "Interior Ministry
            # investigates Y" is a high-scoring pair of different events. A judged
            # pair costs ~120 tokens; at this volume that is a fraction of a cent.
            #
            # `auto_merge=True` restores it for the offline model-comparison
            # tools, which call this with adjudicate_fn=None and would otherwise
            # measure zero merges (compare_models.py, eval_models.py).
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
        # Report the cut. The cap has been binding on every observed run (300 of
        # 300 on 2026-09-20, both builds) and nothing said so, which made it
        # impossible to know whether candidates were being discarded or had
        # simply run out. The score at the cut is what tells you whether the
        # discarded tail is plausible same-event material or noise.
        if len(borderline) > adjudicate_cap:
            print(
                f"       merge candidates: {len(borderline)} over floor "
                f"{adjudicate_floor}, capped at {adjudicate_cap}; "
                f"cut at score {borderline[adjudicate_cap - 1][2]:.3f}, "
                f"lowest discarded {borderline[-1][2]:.3f}"
            )
        else:
            print(
                f"       merge candidates: {len(borderline)} over floor "
                f"{adjudicate_floor}, cap {adjudicate_cap} not binding"
            )
        # The merge trace: every pair over the floor - not just the capped
        # 300 - with the evidence each side carries. Written for the Jev
        # merge experiment (score every candidate, sort, choose a threshold),
        # and for debugging merges from real traffic rather than published
        # output, which has already lost the precursor structure.
        if trace is not None:
            def _story(k: int) -> dict:
                members = clusters[labelled[k]]
                lead = max(members, key=lambda m: len((m.get("body") or m.get("summary") or "").strip()))
                return {
                    "k": k,
                    "en": labels[labelled[k]].get("headline_en", ""),
                    "orig": [(m.get("title") or "")[:160] for m in members[:3]],
                    "langs": sorted({m.get("lang") or "?" for m in members}),
                    "sources": sorted({m.get("source_name") or "?" for m in members}),
                    "text": (lead.get("body") or lead.get("summary") or "").strip()[:280],
                    "n_articles": len(members),
                }
            trace["floor"] = adjudicate_floor
            trace["cap"] = adjudicate_cap
            trace["stories"] = [_story(k) for k in range(len(labelled))]
            trace["pairs"] = [
                {"a": a, "b": b, "tfidf": round(float(sc), 4), "rank": r + 1,
                 "judged": r < adjudicate_cap, "initial": "not_judged"}
                for r, (a, b, sc) in enumerate(borderline)
            ]
        borderline = borderline[:adjudicate_cap]

        def evidence(k: int) -> dict:
            """What the judge gets to compare.

            One title per side was not enough to separate two stories that share
            a city and a medium. It now sees up to two original titles and a
            snippet of the lead article's text, which is where the concrete
            facts live - the sentence length, the figure, the named institution
            the gate below requires.
            """
            members = clusters[labelled[k]][:2]
            # The excerpt comes from whichever member actually has text, not
            # from members[0]. 93 of 225 published Morocco articles on
            # 2026-09-20 reached us through Google News, which carries a title
            # and nothing else; when such an article happened to lead a cluster
            # the judge was handed an empty excerpt even though a sibling
            # article had the body. Same-event calls turn on the concrete facts
            # in that text, so sending none of it when some exists is a pure
            # loss. Titles still come from the first two members, unchanged.
            all_members = clusters[labelled[k]]
            lead = max(
                all_members,
                key=lambda m: len((m.get("body") or m.get("summary") or "").strip()),
            )
            body = (lead.get("body") or lead.get("summary") or "").strip()
            return {
                "en": labels[labelled[k]]["headline_en"],
                "orig": [(m.get("title") or "")[:140] for m in members],
                "text": body[:280],
            }

        verdicts = adjudicate_fn(
            [(evidence(a), evidence(b)) for a, b, _ in borderline]
        )
        # Every initial verdict is kept, not just the yeses. True merges, False
        # is real evidence of two different events, None means nobody knows.
        judged = {(a, b): v for (a, b, _), v in zip(borderline, verdicts)}
        affirmed = {pair for pair, v in judged.items() if v is True}
        _word = {True: "same", False: "different", None: "no_verdict"}
        if trace is not None:
            for row in trace["pairs"]:
                if row["judged"]:
                    row["initial"] = _word[judged.get((row["a"], row["b"]))]
        for a, b in affirmed:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
                merges += 1

        # REVALIDATE ANYTHING BIGGER THAN A PAIR.
        #
        # Merging is union-find, so affirming A-B and B-C puts A and C in one
        # story without anyone ever comparing them. That is how one wrong
        # verdict becomes contagious: an e-commerce story judged the same event
        # as a Tangier sentencing dragged a second, genuinely related article in
        # behind it. So every component of three or more precursors has its
        # unjudged pairs judged too, and a member that contradicts the rest is
        # pushed back out. Few components reach this size, so the extra calls
        # are a rounding error.
        comps: dict[int, list[int]] = {}
        for k in range(len(labelled)):
            comps.setdefault(find(k), []).append(k)

        # Two bugs fixed here on 2026-09-23, both found by Codex and both
        # verified in the code.
        #
        # 1. Revalidation used to re-ask every pair that was not AFFIRMED -
        #    including pairs the initial pass had already judged "different".
        #    Same evidence, same judge, same question, asked twice. Those
        #    verdicts are now reused, and only pairs with no usable verdict yet
        #    (never compared, or a failed call) are asked.
        #
        # 2. Revalidation used to treat every non-yes as a contradiction and
        #    evict members on it, so a failed or missing call - a provider hang,
        #    a truncated batch - split correct stories apart with no evidence.
        #    Only an explicit "different events" or a stated conflict counts as
        #    denied now. Unknown keeps the member where union-find put it.
        in_group = [
            (x, y)
            for members in comps.values() if len(members) >= 3
            for i, x in enumerate(sorted(members))
            for y in sorted(members)[i + 1:]
            if (x, y) not in affirmed
        ]
        reused = {pair for pair in in_group if judged.get(pair) is False}
        implied = [pair for pair in in_group if judged.get(pair) is None]
        extra = (
            adjudicate_fn(
                [(evidence(x), evidence(y)) for x, y in implied], phase="revalidation"
            )
            if implied else []
        )
        denied = reused | {pair for pair, v in zip(implied, extra) if v is False}
        if trace is not None:
            trace["revalidation"] = (
                [{"a": x, "b": y, "verdict": "different", "reused": True} for x, y in reused]
                + [{"a": x, "b": y, "verdict": _word[v], "reused": False}
                   for (x, y), v in zip(implied, extra)]
            )
        unknown = sum(v is None for v in extra)
        if in_group:
            print(f"       revalidation: {len(in_group)} in-group pair(s) - "
                  f"{len(reused)} already judged different (reused), "
                  f"{len(implied)} asked; {len(denied)} denied, "
                  f"{unknown} unknown (kept, not evicted)")
        if in_group:
            if denied:
                offenders: dict[int, int] = {}
                for x, y in denied:
                    offenders[x] = offenders.get(x, 0) + 1
                    offenders[y] = offenders.get(y, 0) + 1
                # Rebuild from affirmed edges only, minus the members that
                # contradict their own component the most.
                evicted = set()
                for members in comps.values():
                    if len(members) < 3:
                        continue
                    bad = sorted(
                        (m for m in members if offenders.get(m)),
                        key=lambda m: (-offenders[m], m),
                    )
                    while bad and any(
                        (x, y) in denied
                        for x in members if x not in evicted
                        for y in members if y > x and y not in evicted
                    ):
                        evicted.add(bad.pop(0))
                if trace is not None:
                    trace["evicted"] = sorted(evicted)
                if evicted:
                    parent[:] = list(range(len(labelled)))
                    merges = 0
                    for a, b in affirmed:
                        if a in evicted or b in evicted:
                            continue
                        ra, rb = find(a), find(b)
                        if ra != rb:
                            parent[max(ra, rb)] = min(ra, rb)
                            merges += 1
                    print(f"       merge revalidation split off {len(evicted)} "
                          f"precursor(s) that contradicted their own group")

    if not merges:
        return clusters, labels, 0, []

    groups: dict[int, list[int]] = {}
    for k in range(len(labelled)):
        groups.setdefault(find(k), []).append(k)

    out_clusters, out_labels, absorbed = [], [], set()
    regrouped: list[int] = []
    for root, members in groups.items():
        idxs = [labelled[m] for m in members]
        absorbed.update(idxs)
        merged: list[dict] = []
        for i in idxs:
            merged.extend(clusters[i])
        # Provisional label: the highest beat level among the contributors, then
        # the largest contributor. Taking the largest cluster's label alone was
        # actively wrong on the biggest stories - a 25-article Algerian wildfire
        # crisis (12 dead, national mourning) was published as "Funeral of fire
        # victims in Jijelli (video)", and Tunisia's national water crisis as
        # "Ariana: a mineral water distributor placed in custody", because in
        # each case the largest single precursor was a narrow sub-story.
        #
        # This is only a fallback. A cluster built from several precursors is
        # reported in `regrouped` so the caller can re-triage it against its
        # whole membership, which is the correct fix - see run.py.
        rank = {"central": 3, "relevant": 2, "marginal": 1, "off_beat": 0}
        best = max(
            idxs,
            key=lambda i: (
                rank.get((labels[i] or {}).get("beat_relevance"), 0),
                len(clusters[i]),
            ),
        )
        if len(idxs) > 1:
            regrouped.append(len(out_clusters))
        out_clusters.append(merged)
        out_labels.append(labels[best])

    for i, cluster in enumerate(clusters):
        if i not in absorbed:
            out_clusters.append(cluster)
            out_labels.append(labels[i])
    return out_clusters, out_labels, merges, regrouped
