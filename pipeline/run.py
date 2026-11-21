#!/usr/bin/env python3
"""Daily digest pipeline for one country.

    python run.py morocco [--window 48] [--no-enrich] [--effort low]

Writes a frozen JSON snapshot to web/data/<country>.json. The web app and (later)
the email renderer both read that snapshot - the digest is a data structure, not
a page, which is what keeps the email surface cheap to add.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from cluster import (  # noqa: E402
    cluster_age_days,
    cluster_items,
    apply_groups,
    link_crosslingual,
)
from enrich import enrich_all  # noqa: E402
import browser  # noqa: E402
import junkgate  # noqa: E402
import jevmerge  # noqa: E402
import transgate  # noqa: E402
import fetch as fetch_mod  # noqa: E402
import freshness  # noqa: E402
import intake  # noqa: E402
from fetch import fetch_source  # noqa: E402
from label import MODEL as LABEL_MODEL  # noqa: E402
from label import (  # noqa: E402
    beat_weight,
    is_excluded,
    provenance,
    strip_label_words,
    summarise_clusters,
    triage_clusters,
    triage_posts,
)
from quality import country_patterns, partition  # noqa: E402
from score import diversify, pick_lead, score_cluster  # noqa: E402

import overview  # noqa: E402

import llm  # noqa: E402
import x_attach  # noqa: E402
import x_fetch  # noqa: E402
import research  # noqa: E402

WEB_DATA = ROOT.parent / "web" / "data"


def _load_dotenv() -> None:
    """Populate missing API keys from a gitignored .env, for local runs.

    CI supplies both keys as repo secrets; on a laptop they live in .env. Only
    fills what is not already set, so the environment always wins.
    """
    path = ROOT.parent / ".env"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        os.environ.setdefault(name.strip(), value.strip().strip("'\""))

# Well inside the workflow's 30-minute job ceiling, so we die with a usable
# stack dump rather than being cancelled with none.
# 25 minutes: still under the workflow's 30-minute ceiling, so the stack dump
# fires before GitHub kills the job silently. It was 15. On 2026-09-23 the
# first production run of the junk gate (+~2 min) on an election-day intake
# (465 articles) hit a DeepInfra hang in merge revalidation; one hung call
# costs up to TIMEOUT=180s per attempt before falling through to Haiku, and
# the watchdog killed the run with those calls still inside that budget.
WATCHDOG_SECONDS = 1500.0


def _union(groups: list[list[int]]) -> list[list[int]]:
    """Connected components of overlapping index groups (merge groups plus
    forced translation edges), for cluster.apply_groups."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in groups:
        for x in g[1:]:
            parent[find(x)] = find(g[0])
        find(g[0])
    comps: dict[int, list[int]] = {}
    for x in parent:
        comps.setdefault(find(x), []).append(x)
    return [sorted(c) for c in comps.values() if len(c) > 1]


def gate_0(items: list[dict], patterns: list[str]) -> tuple[list[dict], list[dict]]:
    """Structural pre-filter on URL and subdomain only.

    Matches whole path SEGMENTS, not substrings. As a substring filter this
    dropped "recettes-fiscales-en-hausse" - tax revenues - because "recettes"
    is both recipes and revenues, the exact ambiguity that makes content
    keywords unsafe in French. Segment matching also means a pattern like
    `sport` cannot fire inside `transport`.

    Deliberately never matches on the headline. Everything dropped here is
    returned so it can be audited.
    """
    kept, dropped = [], []
    for it in items:
        url = (it.get("url") or "").lower()
        host = urlparse(url).netloc
        segments = {s for s in urlparse(url).path.split("/") if s}
        hit = any(
            (p in host) if "." in p else (p.strip("/") in segments)
            for p in patterns
        )
        (dropped if hit else kept).append(it)
    return kept, dropped


def build(
    country: str,
    window: int,
    do_enrich: bool,
    effort: str,
    label_budget: int,
    enrich_deadline: float,
    do_x: bool = True,
) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
    sources = [s for s in cfg["sources"] if s.get("active", True)]
    x_accounts = [a for a in cfg.get("x_accounts", []) if a.get("active", True)]
    # X accounts that are NEWS SOURCES (`method: x` under `sources`), not
    # commentary: Iraq's @AlArabiya_Iraq, whose website answers 403 to
    # everything. Fetched in the same call as the commentary accounts - two
    # fetch_accounts calls would overwrite each other's cache (x_fetch
    # _load_cached drops accounts it was not given) - then turned into
    # articles before gate 0.
    x_news = [s for s in sources if s["method"] == "x"]
    sources = [s for s in sources if s["method"] != "x"]

    print(f"[1/7] fetch  ({len(sources)} sources, {window}h window)")
    # First pass only; sources it lost are retried after the X fetch below,
    # which fills the wait (intake.py).
    fetched = intake.first_pass(sources, window, _safe_fetch)
    health, raw = [], []

    # X posts are fetched here alongside the news, but judged and attached in
    # stage 6 - attachment matches an English gloss against an English story
    # headline, so it cannot run until the stories have been labelled.
    posts: list[dict] = []
    news_handles = {s["handle"].lower(): s for s in x_news}
    # DIGEST_X_TRACE=<path>: every raw post, the replies dropped, every
    # translation candidate with its similarity, each post's gloss and the Jev
    # attach scores. For reviewing the X layer; uploaded by CI, never published.
    x_trace: dict = {}
    if x_news and not do_x:
        print(f"       x: --no-x, so {len(x_news)} X news source(s) skipped too")
        health.extend({"id": s["id"], "name": s["name"], "count": 0} for s in x_news)
    if do_x and (x_accounts or x_news):
        print(f"       ({len(x_accounts)} X accounts, {len(x_news)} X news sources)")
        try:
            terms = cfg.get("x_topic_terms") or []
            # News sources first: they make stories, and if the X fetch stops
            # early (x_fetch.X_BUDGET_S / OUTAGE_STREAK) commentary is what
            # should go missing.
            posts = x_fetch.fetch_accounts(
                [{"handle": s["handle"], "name": s["name"], "alignment": s["alignment"]}
                 for s in x_news]
                + [{**a, "topic_terms": terms} if a.get("topic_filter") and terms else a
                   for a in x_accounts],
                window,
                cache_path=ROOT / "cache" / f"x-posts-{country}.json",
            )
            news_posts = [p for p in posts if p["handle"].lower() in news_handles]
            posts = [p for p in posts if p["handle"].lower() not in news_handles]
            for src in x_news:
                arts = x_fetch.as_articles(
                    [p for p in news_posts if p["handle"].lower() == src["handle"].lower()],
                    src)
                raw.extend(arts)
                health.append({"id": src["id"], "name": src["name"], "count": len(arts)})
                print(f"       {src['id']:14s} {len(arts):4d}  (X posts as articles)")
            x_trace["raw"] = [
                {"id": p["id"], "handle": p["handle"], "lang": p["lang"],
                 "is_reply": p.get("is_reply"), "reply_to": p.get("reply_to"),
                 "text": p["text"]}
                for p in posts
            ]
            raw_ids = {p["id"] for p in posts}
            posts, n_replies = x_fetch.drop_replies(posts)
            x_trace["dropped_as_reply"] = sorted(raw_ids - {p["id"] for p in posts})
            print(f"       x: dropped {n_replies} replies to other people, "
                  f"{len(posts)} own posts left")
            posts, x_stats = x_fetch.collapse_duplicates(
                posts, trace=x_trace.setdefault("translation_pairs", []))
            if x_stats:
                print(
                    f"       x: {len(posts)} posts after collapsing "
                    f"{x_stats['threads']} thread parts, "
                    f"{x_stats['translations']} translations, "
                    f"{x_stats['near_duplicates']} near-duplicates"
                )
        except x_fetch.XConfigError as exc:
            print(f"       x: skipped - {exc}")
        except Exception as exc:  # noqa: BLE001 - X must never break the digest
            print(f"       x: ERROR {type(exc).__name__}: {exc}")
            posts = []

    # Retry what the first pass lost, then carry over the last run's articles
    # for anything still failing (intake.py; the 04/10 Google News outage).
    news_raw, news_health = intake.recover(
        fetched, window, ROOT / "cache" / f"fetched-{country}.json", _safe_fetch)
    raw = news_raw + raw
    health = news_health + health

    kept, dropped = gate_0(raw, cfg.get("exclude_url_patterns", []))
    # Pre-enrichment pass: cheap, and stops us paying to enrich obvious junk.
    # Items with no title yet (sitemap sources) are deferred to the second pass.
    title_filters = country_patterns(cfg)
    kept, junk = partition(kept, pre_enrich=True, extra=title_filters)
    junk_total = sum(len(v) for v in junk.values())
    summary = ", ".join(f"{k} {len(v)}" for k, v in sorted(junk.items()))
    print(
        f"[2/7] gate 0: dropped {len(dropped)} on URL, "
        f"{junk_total} as non-articles ({summary or 'none'}); kept {len(kept)}"
    )

    seen, items = set(), []
    for it in kept:
        if it["url_hash"] not in seen:
            seen.add(it["url_hash"])
            items.append(it)
    print(f"       deduped to {len(items)}")

    if do_enrich:
        print(f"[3/7] enrich {len(items)} article pages")
        items = enrich_all(items, deadline_seconds=enrich_deadline)
        # Now that Google links have resolved: one article reached twice (a
        # carried-over copy, or two Google links to one page) goes once.
        items, n_dup = intake.dedupe_resolved(items)
        if n_dup:
            print(f"       same resolved URL: dropped {n_dup} duplicate(s)")
    else:
        print("[3/7] enrich skipped (--no-enrich)")
        for it in items:
            it.setdefault("body", it.get("summary", ""))

    # Second pass at the URL gate. Google News items arrive as
    # news.google.com/rss/articles/CBMi... redirects, so the pass above matched
    # nothing on them - the publisher's own path, which is the only thing these
    # patterns can read, did not exist yet. Enrichment has now replaced the URL
    # with the resolved one, so the same patterns finally see something.
    # Measured on 2026-09-20: gate 0 dropped 3 of 366 articles, while 13
    # Yabiladi forum, album, profile and prayer-time pages went through to the
    # published digest with their category sitting in plain sight in the URL.
    items, dropped_late = gate_0(items, cfg.get("exclude_url_patterns", []))
    if dropped_late:
        dropped.extend(dropped_late)
        print(f"       post-enrich URL gate: dropped {len(dropped_late)}")

    # Section filtering that can only happen after enrichment: sources whose
    # section exists only in the page's JSON-LD (SNRT publishes everything at
    # /[lang]/article/<id>), and every Google News item, which was a
    # news.google.com redirect at fetch time and has only now resolved to the
    # publisher's URL and page (fetch.late_section_gate).
    before_sec = items
    items, dropped_late_sec = fetch_mod.late_section_gate(items, sources)
    kept_ids = {id(it) for it in items}
    section_removed = [it for it in before_sec if id(it) not in kept_ids]
    if dropped_late_sec:
        detail = ", ".join(f"{k} {v}" for k, v in dropped_late_sec.most_common())
        print(
            f"       post-enrich section gate: dropped "
            f"{sum(dropped_late_sec.values())} ({detail})"
        )
    print(f"       {browser.status()}")

    # ---- The junk gate. Jev, asked a bank of narrow questions, one article at
    # a time. See pipeline/config/junk_questions.yml for the bank and
    # pipeline/src/junkgate.py for why it is shaped the way it is.
    #
    # Removal is decided PER QUESTION AND COUNTRY: a question removes articles
    # only where junk_questions.yml lists it under `countries.<c>.approved`;
    # everywhere else it is report-only (records, removes nothing). That is how
    # Morocco keeps its 18 approved exclusions while Algeria and Tunisia start
    # with none.
    #
    # DIGEST_JUNK_MODE is an emergency override only: `report` removes nothing
    # anywhere, `off` makes no calls. Unset (or the old `drop`) = the approvals.
    #
    # It never breaks the digest: a missing key, a failed call or an empty
    # title all keep the article.
    # ---- The translation gate (src/transgate.py): a newsroom's straight
    # translations are paired before the junk gate, so it pays for one copy.
    # Iraq's Shafaq, 964 and Rudaw: 64 of 121 English articles on 27/09 were
    # the same report as that newsroom's Arabic one. The Arabic copy inherits
    # the English one's junk verdict, is forced into its story, and is shown
    # as a link on it (see the module docstring for why it is not deleted).
    # Country title filters again, now that enrichment has filled the titles
    # sitemap-only sources lacked (Rudaw) - still before any paid question.
    if title_filters:
        items, junk_titles = partition(items, extra=title_filters)
        for reason, rows in junk_titles.items():
            junk.setdefault(reason, []).extend(rows)
        n_t = sum(len(v) for v in junk_titles.values())
        if n_t:
            print(f"       country title filters: dropped {n_t} "
                  f"({', '.join(f'{k} {len(v)}' for k, v in junk_titles.items())})")

    translation_trace: list[dict] = []
    if cfg.get("translation_gate") and items:
        tkey = junkgate._key()
        memory = ROOT / "cache" / f"junk-{country}.json"
        junkgate.load_memory(memory)
        translation_trace = transgate.link(items, cfg["translation_gate"], tkey)
        junkgate.save_memory(memory)
        print(f"       translation gate: {len(translation_trace)} candidate pair(s), "
              f"{sum(t['drop'] for t in translation_trace)} Arabic copies ride on "
              f"their English one (not junk-gated)")

    junk_mode = (os.getenv("DIGEST_JUNK_MODE") or "approved").strip().lower()
    # Opt-in per country via `junk_gate: true` in its config. Until 2026-09-26
    # the bank was worded for Morocco only, and running it elsewhere produced
    # nonsense: `foreign` flagged 79 of 246 Algerian and 134 of 323 Tunisian
    # articles, because their domestic news read as foreign from a Moroccan
    # frame. The bank is now rendered per country (junkgate.load_bank).
    judged: list[dict] = []
    if junk_mode != "off" and cfg.get("junk_gate") and items:
        key = junkgate._key()
        if not key:
            print("       junk gate: skipped (no AI_GATEWAY_API_KEY)")
        else:
            bank = junkgate.load_bank(country)
            t_junk = time.time()
            memory = ROOT / "cache" / f"junk-{country}.json"
            junkgate.load_memory(memory)
            def _judge(it: dict) -> None:
                it["junk"] = junkgate.judge(it, bank, key)
            # A confirmed translation is not asked about: it follows its
            # English copy (transgate.py).
            judged = [it for it in items if not it.get("translation_of")]
            with ThreadPoolExecutor(junkgate.WORKERS) as pool:
                list(pool.map(_judge, judged))
            junkgate.save_memory(memory)
            fired = Counter(q for it in judged for q in it["junk"]["fired"])
            would = sum(1 for it in judged if it["junk"]["fired"])
            print(f"       {junkgate.stats()} in {time.time() - t_junk:.0f}s")
            if fired:
                detail = ", ".join(f"{q} {n}" for q, n in fired.most_common())
                print(f"       junk gate: {would} of {len(judged)} matched ({detail})")
            n_approved = sum(q["status"] == "exclude" for q in bank["questions"])
            if junk_mode == "report":
                print("       junk gate: DIGEST_JUNK_MODE=report, nothing removed")
            elif not n_approved:
                print(f"       junk gate: no question approved for {country}, "
                      f"report only ({sum(1 for it in judged if it['junk']['fired'])} "
                      f"would be removed)")
            else:
                before = len(items)
                removed = [it for it in judged if it["junk"]["drop"]]
                gone = {it["url_hash"] for it in removed}
                removed += [it for it in items if it.get("translation_of") in gone]
                items = [it for it in items
                         if not (it.get("junk") or {}).get("drop")
                         and it.get("translation_of") not in gone]
                for it in removed:
                    reason = it["junk"]["drop"][0] if it.get("junk") else "translation"
                    junk.setdefault("jev:" + reason, []).append(it)
                junk_total += len(removed)
                print(f"       junk gate: REMOVED {before - len(items)} "
                      f"({n_approved} approved question(s) for {country})")

    # DIGEST_GATE_TRACE=<path>: the evidence behind both post-enrich gates,
    # article by article - what the section gate removed, and every junk
    # question's probabilities and verdict. Reviewing a new country's
    # questions needs the flagged articles AND the survivors from the very
    # build under review, not counts or a refetch. CI uploads it as an
    # artifact; it is never published.
    gate_path = os.getenv("DIGEST_GATE_TRACE")
    if gate_path:
        def _row(it: dict) -> dict:
            return {k: it.get(k) for k in ("source_id", "title", "url", "section", "lang")} | {
                "summary": (it.get("summary") or "")[:200]}
        Path(gate_path).parent.mkdir(parents=True, exist_ok=True)
        Path(gate_path).write_text(json.dumps({
            "country": country,
            "url_removed": [_row(it) for it in dropped],
            "quality_removed": {reason: [_row(it) for it in rows]
                                for reason, rows in junk.items() if not reason.startswith("jev:")},
            "section_removed": [_row(it) for it in section_removed],
            "translations": translation_trace,
            "junk_bank": junkgate.bank_id(bank) if judged else None,
            "junk_model": junkgate.MODEL,
            "junk": [_row(it) | {k: it["junk"].get(k)
                                 for k in ("probs", "states", "fired", "would_drop", "drop")}
                     for it in judged],
        }, ensure_ascii=False))
        print(f"       gate trace -> {gate_path}")

    # Second pass at the junk filter, now that sitemap sources have their
    # og:title.
    items, junk2 = partition(items, extra=title_filters)
    for reason, rows in junk2.items():
        junk.setdefault(reason, []).extend(rows)
        junk_total += len(rows)
    if junk2:
        extra = ", ".join(f"{k} {len(v)}" for k, v in sorted(junk2.items()))
        print(f"       post-enrich junk: {extra}")

    print("[4/7] cluster")
    clusters = link_crosslingual(cluster_items(items))
    clusters.sort(key=len, reverse=True)
    print(f"       {len(clusters)} stories from {len(items)} articles")

    # ---- The labelling cascade. Two passes, cheapest first.
    #
    # Pass 1 (triage) runs on EVERY story, titles only. This is deliberate and
    # load-bearing: the English headlines it produces are what cross-language
    # merging matches on. A previous design labelled only the top ~24 stories,
    # which meant 80% of stories could never merge across languages - measured
    # on a real day, 5 of 8 same-event Arabic/French pairs were lost exactly
    # this way, and every one of them was a guaranteed multi-outlet cluster.
    # Print the resolved chain, not a constant. The labelling passes all degrade
    # politely when no provider answers, so a misconfigured chain produces a
    # digest that publishes normally and is quietly missing every English
    # headline. The one place that is cheap to notice is this line.
    print(f"[5/7] label ({llm.describe()})")
    if not llm.available():
        print("       WARNING: no LLM provider available - the digest will "
              "publish with NO English headlines, summaries or merging")
    # Optional replay fixture: the exact clusters triage sees, bodies included.
    # A published snapshot cannot replay triage - it keeps titles, not text - so
    # a stricter shortlist could otherwise only be judged by a full new run on a
    # different day's news.
    dump = os.getenv("DIGEST_DUMP_CLUSTERS")
    if dump:
        Path(dump).write_text(json.dumps(
            {"country": country, "generated_at": _iso(datetime.now(timezone.utc)),
             "clusters": clusters},
            ensure_ascii=False, default=str,
        ))
        print(f"       dumped {len(clusters)} pre-triage cluster(s) to {dump}")
    triaged = triage_clusters(
        clusters,
        cache_path=ROOT / "cache" / f"triage-{country}.json",
        effort=effort,
        country=country,
        cfg=cfg,
    )
    labels = [
        {
            "headline_en": (t or {}).get("headline_en")
            or (c[0].get("title") or "").strip(),
            "summary_en": "",
            # None, not "politics". A fabricated default made 163 of 173 stories
            # claim they were politics stories.
            "iptc_topic": (t or {}).get("iptc_topic"),
            "beat_relevance": (t or {}).get("beat_relevance"),
            "labelled": bool(t),
        }
        for c, t in zip(clusters, triaged)
    ]
    n_triaged = sum(1 for t in triaged if t)
    print(f"       triaged {n_triaged} of {len(clusters)} stories")

    # Merge Arabic and French precursors of one story using the English
    # headlines just produced: bge-m3 embeddings shortlist 10 neighbours per
    # story, one packed Jev call per story judges them, pairs >= 0.85 merge
    # (pipeline/src/jevmerge.py). Qwen no longer judges merges. If either API
    # is unavailable nothing merges and the digest still builds.
    # DIGEST_MERGE_TRACE=<path>: write every Jev score, neighbour list and
    # group to a JSON file (CI uploads it as an artifact, never published).
    trace_path = os.getenv("DIGEST_MERGE_TRACE")
    jev = None
    try:
        jev = jevmerge.propose(clusters, labels, extend_bar=cfg.get("merge_lead_bar"))
    except Exception as exc:  # noqa: BLE001 - a failed merge must not break a build
        print(f"       jev merge: ERROR {type(exc).__name__}: {exc}")
    # A confirmed translation pair (transgate.py) is a merge edge whatever the
    # headlines score: without it 11 of 64 translation pairs were published as
    # two stories on 27/09 (Jev 0.66-0.84 on the English headlines).
    where = {a["url_hash"]: k for k, c in enumerate(clusters) for a in c}
    translation_edges = [[where[a["url_hash"]], where[a["translation_of"]]]
                         for c in clusters for a in c
                         if a.get("translation_of") in where
                         and where[a["url_hash"]] != where[a["translation_of"]]]
    merges, regrouped = 0, []
    if translation_edges:
        print(f"       translation pairs: {len(translation_edges)} split across "
              f"stories, joined")
    if jev:
        st_ = jev["stats"]
        sizes = [len(g) for g in jev["groups"]]
        print(f"       jev merge: {st_['stories']} stories, {st_['calls']} calls, "
              f"{st_['failed']} failed, ${st_['cost_usd']}, {st_['seconds']}s -> "
              f"{len(jev['edges'])} pair(s) >= {jev['threshold']} into {len(sizes)} "
              f"stories (largest {sizes[:5]})")
        clusters, labels, merges, regrouped = apply_groups(
            clusters, labels, _union(jev["cluster_groups"] + translation_edges))
        if trace_path:
            Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
            Path(trace_path).write_text(json.dumps(
                {"country": country, "generated_at": datetime.now(timezone.utc).isoformat(),
                 "jev": jev}, ensure_ascii=False))
            print(f"       merge trace -> {trace_path}")
    else:
        print("       jev merge: unavailable, nothing merged")
        if translation_edges:
            clusters, labels, merges, regrouped = apply_groups(
                clusters, labels, _union(translation_edges))
    if merges:
        print(f"       merged {merges} precursor(s) into other stories")

    # Re-headline every cluster that absorbed another. A merged story starts
    # with the label of one of its parts, which is wrong precisely where it
    # matters most: a 25-article Algerian wildfire crisis (12 dead, national
    # mourning) was published as "Funeral of fire victims in Jijelli (video)".
    #
    # Qwen rewrites the HEADLINE and topic only. Relevance stays the highest of
    # the parts (set by apply_groups) and never goes down: on 24/09 the
    # re-label judged the 10-part election-results story from two titles,
    # called it "relevant", and the day's biggest story never reached the
    # ranker. For the same reason Qwen now sees one title per outlet (up to
    # 6), not the first two articles.
    if regrouped:
        def spread(cluster: list[dict], n: int = 10) -> list[dict]:
            # Round-robin over outlets: every outlet's first article, then
            # every outlet's second, ... - so "what most report" is judged on
            # a sample that reflects the story's mix, not on one title each.
            by: dict[str, list[dict]] = {}
            for a in cluster:
                by.setdefault(a.get("source_name") or a.get("source") or "", []).append(a)
            picked: list[dict] = []
            while len(picked) < min(n, len(cluster)):
                for rows in by.values():
                    if rows and len(picked) < n:
                        picked.append(rows.pop(0))
            return picked

        redo = [spread(clusters[i]) for i in regrouped]
        print(f"[5b/7] re-headline {len(redo)} merged story/stories on full membership")
        again = triage_clusters(redo, cache_path=None, country=country, cfg=cfg,
                                max_titles=10, merged=True)
        fixed = 0
        for i, t in zip(regrouped, again):
            if not t:
                continue
            before = (labels[i] or {}).get("headline_en")
            labels[i] = {
                "headline_en": t.get("headline_en") or before,
                "summary_en": (labels[i] or {}).get("summary_en", ""),
                "iptc_topic": t.get("iptc_topic") or (labels[i] or {}).get("iptc_topic"),
                "beat_relevance": (labels[i] or {}).get("beat_relevance"),
                "labelled": True,
            }
            fixed += bool(before and labels[i]["headline_en"] != before)
        print(f"       {fixed} merged story/stories got a new headline")

    # Within a merged story, a newsroom that published the same piece in both
    # languages contributes one copy: the French one, per the reader's
    # preference. Arabic-only stories are untouched - dropping those would lose
    # coverage, and triage has already given them an English headline.
    #
    # A confirmed translation (transgate.py) whose English copy is in the same
    # story is folded into that copy's `translations` link the same way.
    dropped_ar = 0
    for k, cluster in enumerate(clusters):
        fr_rooms = {a.get("newsroom") for a in cluster if a.get("lang") == "fr"}
        hashes = {a["url_hash"] for a in cluster}
        kept = [
            a
            for a in cluster
            if not (a.get("lang") == "ar" and a.get("newsroom") in fr_rooms)
            and a.get("translation_of") not in hashes
        ]
        if kept and len(kept) < len(cluster):
            dropped_ar += len(cluster) - len(kept)
            clusters[k] = kept
    if dropped_ar:
        print(f"       folded {dropped_ar} Arabic duplicate(s) into same-newsroom "
              f"French/English copies")

    # Pass 2 (summaries + topics) only for stories that can reach the ranked
    # view: salience-ranked, off_beat excluded. The long tail appears only in
    # All headlines, which is deliberately left untranslated.
    now = datetime.now(timezone.utc)
    sal = [
        score_cluster(c, beat=beat_weight(lab), now=now)["salience"]
        for c, lab in zip(clusters, labels)
    ]
    candidates = [
        i
        for i in sorted(range(len(clusters)), key=lambda i: sal[i], reverse=True)
        if not is_excluded(labels[i])
    ][:label_budget]
    summaries = summarise_clusters(
        [clusters[i] for i in candidates],
        cache_path=ROOT / "cache" / f"summaries-{country}.json",
        effort=effort,
        country=country,
        cfg=cfg,
    )
    for slot, i in enumerate(candidates):
        if summaries[slot]:
            labels[i]["summary_en"] = strip_label_words(
                summaries[slot].get("summary_en", ""))
    print(f"       summarised {sum(1 for s in summaries if s)} of {len(candidates)} candidates")

    # ---- X commentary. Posts are judged per item (unlike articles, where the
    # outlet is the filter) and then attached to the story they comment on.
    #
    # Attachment compares each post (English gloss + original text) with the
    # stories' English headlines: embeddings shortlist, Jev decides
    # (x_attach.py). Qwen writes the gloss and relevance; it no longer picks
    # the story.
    print("[6/7] x commentary")
    attachments: dict[int, list[dict]] = {}
    residue: list[dict] = []
    if posts:
        verdicts = triage_posts(
            posts,
            cache_path=ROOT / "cache" / f"x-triage-{country}.json",
            effort=effort,
            country=country,
            cfg=cfg,
        )
        for post, verdict in zip(posts, verdicts):
            if verdict:
                post["gloss_en"] = verdict.get("gloss_en")
                post["beat_relevance"] = verdict.get("beat_relevance")
        if any(verdicts):
            # Which story each post comments on: embeddings shortlist, one
            # Jev call per post (x_attach.py). No Jev -> nothing attaches.
            try:
                scored = x_attach.score_posts(posts, clusters, labels)
            except Exception as exc:  # noqa: BLE001 - X must never break a build
                print(f"       x-attach: ERROR {type(exc).__name__}: {exc}")
                scored = None
            if scored:
                st_ = scored["stats"]
                print(f"       x-attach: {st_['posts']} posts, {st_['calls']} Jev calls, "
                      f"{st_['failed']} failed, ${st_['cost_usd']}, {st_['seconds']}s")
            attachments, residue = x_attach.attach_posts(posts, labels, scored)
            if os.getenv("DIGEST_X_TRACE"):
                x_trace["posts"] = [
                    {**x_attach.render_post(p), "variants": p.get("variants") or []}
                    for p in posts
                ]
                x_trace["attach_scores"] = {
                    pid: [[labels[i].get("headline_en"), v] for i, v in rows]
                    for pid, rows in ((scored or {}).get("scores") or {}).items()}
                x_trace["attached"] = {labels[i].get("headline_en"): [p["id"] for p in rows]
                                       for i, rows in attachments.items()}
                Path(os.environ["DIGEST_X_TRACE"]).parent.mkdir(parents=True, exist_ok=True)
                Path(os.environ["DIGEST_X_TRACE"]).write_text(
                    json.dumps(x_trace, ensure_ascii=False, default=str))
                print(f"       x trace -> {os.environ['DIGEST_X_TRACE']}")
            n_attached = sum(len(v) for v in attachments.values())
            dropped_posts = sum(
                1 for p in posts if p.get("beat_relevance") in x_attach.DROP_LEVELS
            )
            print(
                f"       {len(posts)} posts: {dropped_posts} off-beat, "
                f"{n_attached} attached to stories, {len(residue)} unattached"
            )
        else:
            # No key, or every batch failed. Showing unjudged posts would put
            # holiday snaps next to a corruption story, so show none.
            print(f"       {len(posts)} posts fetched but not triaged; X omitted")
    elif do_x and x_accounts:
        print("       no posts in window")

    print("[7/7] score + publish")
    stories = []
    for i, (cluster, label) in enumerate(zip(clusters, labels)):
        # An LLM label supersedes the heuristic; None falls back to beat.py.
        beat = beat_weight(label)
        components = score_cluster(cluster, beat=beat, now=now)
        # Google News can serve one article under two URLs, so the url_hash
        # dedupe upstream misses it and the same Yabiladi headline rendered
        # twice inside a story. Same outlet + same title = one row. Dedupe
        # BEFORE picking the lead, so the lead is always a surviving row.
        seen_rows: set = set()
        deduped = []
        for a in sorted(
            cluster, key=lambda it: it.get("published_at") or now, reverse=True
        ):
            key = (a.get("source_name"), (a.get("title") or "").strip())
            if key in seen_rows:
                continue
            seen_rows.add(key)
            deduped.append(a)
        lead = pick_lead(deduped)
        articles = deduped
        stories.append(
            {
                "id": f"{country[:2]}-{now:%Y%m%d}-{i:03d}",
                "headline_en": label["headline_en"],
                "summary_en": label["summary_en"],
                "topic": label["iptc_topic"],
                "beat_relevance": label.get("beat_relevance"),
                "labelled": label.get("labelled", False),
                # A story sourced only from corroboration-only outlets stays
                # out of the ranked view but remains in All headlines.
                "corroboration_only": all(
                    a.get("corroboration_only") for a in cluster
                ),
                "excluded": is_excluded(label)
                or all(a.get("corroboration_only") for a in cluster),
                "day_n": cluster_age_days(cluster, now),
                # The date the story broke, so the UI can say "since yesterday"
                # in calendar terms. day_n is a rolling 24h count, which reads
                # wrong: "day 2" covers both 2am this morning and 40 hours ago.
                "first_published": _iso(
                    min(
                        (
                            a["published_at"]
                            for a in cluster
                            if a.get("published_at")
                        ),
                        default=None,
                    )
                ),
                "salience": round(components.pop("salience"), 4),
                "components": {k: round(v, 4) for k, v in components.items()},
                "alignments": sorted(
                    {a.get("alignment", "independent") for a in cluster}
                ),
                "image_url": lead.get("image_url"),
                "articles": [
                    {
                        "source_name": a.get("source_name"),
                        "newsroom": a.get("newsroom"),
                        "alignment": a.get("alignment"),
                        "title": a.get("title"),
                        "url": a.get("url"),
                        "lang": a.get("lang"),
                        "published_at": _iso(a.get("published_at")),
                        "is_lead": a["url_hash"] == lead["url_hash"],
                        # The same newsroom's translated copy, removed by the
                        # translation gate: linked, never counted as an outlet.
                        **({"translations": [
                            {"url": t["url"], "title": t["title"], "lang": t["lang"]}
                            for t in a["translations"]]} if a.get("translations") else {}),
                    }
                    for a in articles
                ],
                # Elite commentary on this story. Capped at one row per author:
                # see x_attach's module docstring for why that cap, rather than
                # any similarity threshold, is what makes this readable.
                "posts": [x_attach.render_post(p) for p in attachments.get(i, [])],
            }
        )

    # Rank, then diversify so one mega-event cannot take the whole page.
    stories.sort(key=lambda s: s["salience"], reverse=True)
    texts = [
        f"{s['headline_en']} {' '.join(a['title'] or '' for a in s['articles'][:3])}"
        for s in stories
    ]
    stories = [stories[i] for i in diversify(stories, texts)]

    # ---- Overview: the running order the page renders. One function shared
    # with pipeline/eval_overview.py, so what is measured is what ships.
    # The previous edition - the last page of an earlier day - for the
    # freshness rules (src/freshness.py): what she already saw.
    previous = freshness.previous_edition(
        WEB_DATA / f"{country}.json", ROOT / "cache" / f"editions-{country}.json",
        f"{now:%Y-%m-%d}")
    order, _ = overview.build_order(stories, cfg, previous=previous, now=now)

    # Research: Jeune Afrique's analysis from the last 10 days, listed on its
    # own (research.py). Independent of everything above; never breaks a build.
    try:
        research_items = research.collect(cfg, country, ROOT / "cache")
    except Exception as exc:  # noqa: BLE001
        print(f"       research: ERROR {type(exc).__name__}: {exc}")
        research_items = []

    return {
        "country": country,
        "display_name": cfg["display_name"],
        "country_code": cfg["country_code"],
        "generated_at": _iso(now),
        "digest_date": f"{now:%Y-%m-%d}",
        "window_hours": window,
        # What produced these labels, so a given day is reproducible: model
        # chain, prompt versions, gazetteer version.
        "provenance": provenance(country, cfg),
        # The running order, as entries rather than stories: one entry per
        # running story, its lead first. The web layer renders a prefix of this
        # and does not rank.
        "overview_order": order,
        "stats": {
            "articles": len(items),
            "stories": len(stories),
            "visible": sum(1 for s in stories if not s["excluded"]),
            "corroboration_only": sum(
                1 for s in stories if s.get("corroboration_only")
            ),
            "dropped_gate0": len(dropped),
            "dropped_junk": junk_total,
            "labelled": sum(1 for s in stories if s["labelled"]),
            "x_posts": len(posts),
            "x_attached": sum(len(v) for v in attachments.values()),
            "x_unattached": len(residue),
            "research": len(research_items),
        },
        "topics": dict(Counter(s["topic"] for s in stories)),
        "junk_dropped": {k: len(v) for k, v in junk.items()},
        "source_health": health,
        "stories": stories,
        # Relevant posts that comment on nothing in today's news. Deliberately
        # NOT promoted into stories of their own: on this account list they are
        # commentary without a subject in the digest, not scoops. (Iraq, where
        # the reader says the outlets are weak, may need the opposite rule.)
        "voices": [x_attach.render_post(p) for p in residue],
        # Longer-form analysis (Jeune Afrique), newest first. Own section.
        "research": research_items,
        # How many days back it reaches, for the page's wording.
        "research_days": max((int(r.get("days", 10)) for r in cfg.get("research") or []),
                             default=None),
    }


def _safe_fetch(source: dict, window: int) -> list[dict]:
    try:
        return fetch_source(source, window)
    except Exception as exc:  # noqa: BLE001 - one bad source must not fail the run
        print(f"       {source['id']:14s} ERROR {type(exc).__name__}: {exc}")
        return []


def _iso(dt) -> str | None:
    return dt.isoformat() if isinstance(dt, datetime) else None


RUN_STARTED = datetime.now(timezone.utc)


def main() -> None:
    # Whole-run watchdog. Twice now a stage has run away with a C-level call
    # holding the GIL, so no Python-level timeout could fire and the CI log
    # showed nothing at all - just a job cancelled at the 30-minute ceiling with
    # no idea which stage was stuck. faulthandler's timer runs on its own OS
    # thread and does not need the GIL, so it still dumps every thread's stack
    # and aborts. A failed run with a stack trace is strictly better than
    # half an hour of silence.
    faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("country")
    # 36 h, not 48 (Tonio, 13/10): at a 06:xx build that keeps the whole
    # previous day and the evening before, and drops the daytime news of two
    # days ago, which the previous page already carried (src/freshness.py).
    ap.add_argument("--window", type=int, default=36)
    ap.add_argument("--no-enrich", action="store_true")
    ap.add_argument(
        "--no-x",
        action="store_true",
        help="Skip the X/Twitter commentary layer (and its API spend).",
    )
    ap.add_argument("--effort", default="medium")
    ap.add_argument(
        "--label-budget",
        type=int,
        default=16,
        help=(
            "How many top-ranked stories get English summaries and topics "
            "(pass 2). Every story already gets an English headline and beat "
            "level from triage (pass 1), and ranking is settled before this "
            "budget applies - so 16 comfortably covers the 14 the country page "
            "renders. The long tail appears only in All headlines, which is "
            "deliberately left untranslated."
        ),
    )
    ap.add_argument(
        "--enrich-deadline",
        type=float,
        default=150.0,
        help=(
            "Wall-clock budget for article enrichment. Anything not enriched "
            "keeps its feed-level data. CI can afford more than a laptop."
        ),
    )
    args = ap.parse_args()
    _load_dotenv()

    digest = build(
        args.country,
        args.window,
        not args.no_enrich,
        args.effort,
        args.label_budget,
        args.enrich_deadline,
        do_x=not args.no_x,
    )

    WEB_DATA.mkdir(parents=True, exist_ok=True)
    out = WEB_DATA / f"{args.country}.json"
    out.write_text(json.dumps(digest, ensure_ascii=False, indent=2))

    s = digest["stats"]
    print(
        f"\nwrote {out.relative_to(ROOT.parent)}  "
        f"{s['stories']} stories ({s['visible']} visible), "
        f"{s['articles']} articles, {s['labelled']} labelled"
    )
    # Jev health for the workflow's alert job (.github/workflows/digest.yml):
    # a morning run where Jev failed still publishes, so without this nobody
    # would know that the page went out unfiltered and unmerged.
    s_ = junkgate._stats
    health = {"country": args.country, "calls_ok": s_["calls"], "failed": s_["errors"],
              "remembered": s_["remembered"], "breaker_open": junkgate.breaker["open"],
              "skipped_after_breaker": junkgate.breaker["skipped"],
              # Sources still failing after retries (intake.py) - published
              # anyway, carried over where possible, but the alert job says so.
              "degraded_sources": [
                  {"id": h["id"], "reason": h.get("reason"), "carried": h.get("carried", 0)}
                  for h in digest["source_health"] if h.get("degraded")]}
    hp = ROOT / "out" / f"jev-health-{args.country}.json"
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(health))
    print(f"       jev health: {health}")

    # The spend line for the models billed per token (Jev's line is printed by
    # the junk gate, X's by x_fetch): Qwen via DeepInfra, Haiku via Anthropic.
    print(llm.usage_report())

    # RUN SUMMARY for the weekly report and the outage alerts (Tonio,
    # 2026-10-04; pipeline/weekly_report.py, pipeline/notify_run.py). One file
    # per country and run with every number both read. Costs are ESTIMATES:
    # list prices times tokens; X from the credit balance before and after.
    # Bookkeeping must never fail a build that has already written its page.
    try:
        llm_rows = {}
        for model, (calls, tin, tout) in sorted(llm.USAGE.items()):
            pin, pout = llm.PRICES.get(model, (0.0, 0.0))
            llm_rows[model] = {"calls": calls, "tokens_in": tin, "tokens_out": tout,
                               "usd": round(tin / 1e6 * pin + tout / 1e6 * pout, 5)}
        xr = x_fetch.LAST_RUN
        x_spent = (xr["credits_before"] - xr["credits_after"]
                   if xr.get("credits_before") is not None and xr.get("credits_after") is not None
                   else None)
        summary = {
            "country": args.country,
            "digest_date": digest.get("digest_date"),
            "run_id": os.getenv("GITHUB_RUN_ID"),
            "run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
            "event": os.getenv("GITHUB_EVENT_NAME"),
            "started_at": RUN_STARTED.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "sources": digest["source_health"],
            "stats": s,
            "jev": {**health, "tokens": s_["tokens"],
                    "usd": round(s_["tokens"] / 1e6 * 0.042, 5),
                    "route": "typesafe" if junkgate._direct_key() else "vercel"},
            "llm": llm_rows,
            "llm_usd": round(sum(r["usd"] for r in llm_rows.values()), 5),
            "x": {**xr, "credits_spent": x_spent,
                  # twitterapi.io: 100,000 credits per US dollar (x_fetch.py header).
                  "usd": round(x_spent / 100_000, 5) if x_spent is not None else None},
        }
        sp = ROOT / "out" / f"run-summary-{args.country}.json"
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    except Exception as exc:  # noqa: BLE001
        print(f"       run summary not written: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
