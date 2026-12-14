#!/usr/bin/env python3
"""Daily digest pipeline for one country.

    python run.py morocco [--window 36] [--no-enrich] [--effort low]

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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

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


# Whole-run watchdog (see main()). 25 minutes stays under the workflow's
# 30-minute job ceiling, so the stack dump fires before GitHub cancels the job
# with no output. It needs the room: one hung DeepInfra call may use its full
# 180 s timeout before falling back to Haiku, and an election-day intake of 465
# articles with such a hang ran past 15 minutes.
WATCHDOG_SECONDS = 1500.0

# Module constants such as jev.ROUTE read the environment at import, so a
# local .env has to be loaded before the pipeline modules are imported. Only
# when run as a script: check_build.py imports this file and must not pick up
# real keys.
if __name__ == "__main__":
    _load_dotenv()

import jev  # noqa: E402
import llm  # noqa: E402
import stages  # noqa: E402
import x_fetch  # noqa: E402
from fetch import fetch_source  # noqa: E402

WEB_DATA = ROOT.parent / "web" / "data"


def build(
    country: str,
    window: int,
    do_enrich: bool,
    effort: str,
    label_budget: int,
    enrich_deadline: float,
    do_x: bool = True,
) -> dict:
    """One country's snapshot: fetch, filter, cluster, label, merge, publish."""
    run = stages.Run.load(country, window, effort, ROOT, WEB_DATA, _safe_fetch)

    fetched = stages.fetch(run, do_x)
    items, removed = stages.screen(run, fetched.articles)
    items = stages.enrich_articles(run, items, removed, do_enrich, enrich_deadline)
    stages.link_translations(run, items, removed)
    items = stages.junk_gate(run, items, removed)
    stages.write_gate_trace(run, removed)
    items = stages.late_quality(run, items, removed)

    clusters = stages.cluster(items)
    # Triage first: the English headlines it writes are what merging matches
    # on, and a merged story is then re-headlined from all its outlets.
    labels = stages.triage(run, clusters)
    clusters, labels, regrouped = stages.merge(run, clusters, labels)
    labels = stages.reheadline(run, clusters, labels, regrouped)
    clusters = stages.fold_duplicates(clusters)

    now = datetime.now(timezone.utc)
    stages.summarise(run, clusters, labels, label_budget, now)
    attachments, residue = stages.x_commentary(run, fetched, clusters, labels, do_x)
    ranked = stages.stories(run, clusters, labels, attachments, now)
    return stages.snapshot(run, now, items, ranked, fetched, removed, attachments, residue)


def _safe_fetch(source: dict, window: int) -> list[dict]:
    try:
        return fetch_source(source, window)
    except Exception as exc:  # noqa: BLE001 - one bad source must not fail the run
        print(f"       {source['id']:14s} ERROR {type(exc).__name__}: {exc}")
        return []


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
    # 36 h, not 48: at a 06:xx build that keeps the whole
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
    s_ = jev.counters
    health = {"country": args.country, "calls_ok": s_["calls"], "failed": s_["errors"],
              "remembered": s_["remembered"], "breaker_open": jev.breaker["open"],
              "skipped_after_breaker": jev.breaker["skipped"],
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

    # RUN SUMMARY for the weekly report and the outage alerts
    # (pipeline/weekly_report.py, pipeline/notify_run.py). One file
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
                    "usd": jev.cost_usd(s_["tokens"]),
                    "route": "typesafe" if jev.direct_api_key() else "vercel"},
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
