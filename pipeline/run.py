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
import sys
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
    link_crosslingual,
    merge_by_english,
)
from enrich import enrich_all  # noqa: E402
from fetch import fetch_source  # noqa: E402
from label import MODEL as LABEL_MODEL  # noqa: E402
from label import (  # noqa: E402
    adjudicate_pairs,
    beat_weight,
    is_excluded,
    summarise_clusters,
    triage_clusters,
)
from quality import partition  # noqa: E402
from score import diversify, pick_lead, score_cluster  # noqa: E402

WEB_DATA = ROOT.parent / "web" / "data"

# Well inside the workflow's 30-minute job ceiling, so we die with a usable
# stack dump rather than being cancelled with none.
WATCHDOG_SECONDS = 900.0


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
) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
    sources = [s for s in cfg["sources"] if s.get("active", True)]

    print(f"[1/6] fetch  ({len(sources)} sources, {window}h window)")
    health, raw = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = pool.map(lambda s: (s, _safe_fetch(s, window)), sources)
        for source, items in results:
            health.append(
                {"id": source["id"], "name": source["name"], "count": len(items)}
            )
            raw.extend(items)
            print(f"       {source['id']:14s} {len(items):4d}")

    kept, dropped = gate_0(raw, cfg.get("exclude_url_patterns", []))
    # Pre-enrichment pass: cheap, and stops us paying to enrich obvious junk.
    # Items with no title yet (sitemap sources) are deferred to the second pass.
    kept, junk = partition(kept, pre_enrich=True)
    junk_total = sum(len(v) for v in junk.values())
    summary = ", ".join(f"{k} {len(v)}" for k, v in sorted(junk.items()))
    print(
        f"[2/6] gate 0: dropped {len(dropped)} on URL, "
        f"{junk_total} as non-articles ({summary or 'none'}); kept {len(kept)}"
    )

    seen, items = set(), []
    for it in kept:
        if it["url_hash"] not in seen:
            seen.add(it["url_hash"])
            items.append(it)
    print(f"       deduped to {len(items)}")

    if do_enrich:
        print(f"[3/6] enrich {len(items)} article pages")
        items = enrich_all(items, deadline_seconds=enrich_deadline)
    else:
        print("[3/6] enrich skipped (--no-enrich)")
        for it in items:
            it.setdefault("body", it.get("summary", ""))

    # Second pass, now that sitemap sources have their og:title.
    items, junk2 = partition(items)
    for reason, rows in junk2.items():
        junk.setdefault(reason, []).extend(rows)
        junk_total += len(rows)
    if junk2:
        extra = ", ".join(f"{k} {len(v)}" for k, v in sorted(junk2.items()))
        print(f"       post-enrich junk: {extra}")

    print("[4/6] cluster")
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
    print(f"[5/6] label ({LABEL_MODEL})")
    triaged = triage_clusters(
        clusters,
        cache_path=ROOT / "cache" / f"triage-{country}.json",
        effort=effort,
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

    # Bridge Arabic and French clusters of the same event using the English
    # headlines just produced; borderline pairs get an LLM same-event verdict.
    # No-op without an API key.
    clusters, labels, merges = merge_by_english(
        clusters, labels, adjudicate_fn=adjudicate_pairs
    )
    if merges:
        print(f"       merged {merges} cross-language pair(s) via English labels")

    # Within a merged story, a newsroom that published the same piece in both
    # languages contributes one copy: the French one, per the reader's
    # preference. Arabic-only stories are untouched - dropping those would lose
    # coverage, and triage has already given them an English headline.
    dropped_ar = 0
    for k, cluster in enumerate(clusters):
        fr_rooms = {a.get("newsroom") for a in cluster if a.get("lang") == "fr"}
        kept = [
            a
            for a in cluster
            if not (a.get("lang") == "ar" and a.get("newsroom") in fr_rooms)
        ]
        if kept and len(kept) < len(cluster):
            dropped_ar += len(cluster) - len(kept)
            clusters[k] = kept
    if dropped_ar:
        print(f"       dropped {dropped_ar} Arabic duplicate(s) of same-newsroom French copies")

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
    )
    for slot, i in enumerate(candidates):
        if summaries[slot]:
            labels[i]["summary_en"] = summaries[slot].get("summary_en", "")
    print(f"       summarised {sum(1 for s in summaries if s)} of {len(candidates)} candidates")

    print("[6/6] score + publish")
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
                    }
                    for a in articles
                ],
            }
        )

    # Rank, then diversify so one mega-event cannot take the whole page.
    stories.sort(key=lambda s: s["salience"], reverse=True)
    texts = [
        f"{s['headline_en']} {' '.join(a['title'] or '' for a in s['articles'][:3])}"
        for s in stories
    ]
    stories = [stories[i] for i in diversify(stories, texts)]

    return {
        "country": country,
        "display_name": cfg["display_name"],
        "country_code": cfg["country_code"],
        "generated_at": _iso(now),
        "digest_date": f"{now:%Y-%m-%d}",
        "window_hours": window,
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
        },
        "topics": dict(Counter(s["topic"] for s in stories)),
        "junk_dropped": {k: len(v) for k, v in junk.items()},
        "source_health": health,
        "stories": stories,
    }


def _safe_fetch(source: dict, window: int) -> list[dict]:
    try:
        return fetch_source(source, window)
    except Exception as exc:  # noqa: BLE001 - one bad source must not fail the run
        print(f"       {source['id']:14s} ERROR {type(exc).__name__}: {exc}")
        return []


def _iso(dt) -> str | None:
    return dt.isoformat() if isinstance(dt, datetime) else None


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
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--no-enrich", action="store_true")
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

    digest = build(
        args.country,
        args.window,
        not args.no_enrich,
        args.effort,
        args.label_budget,
        args.enrich_deadline,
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


if __name__ == "__main__":
    main()
