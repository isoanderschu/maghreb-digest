"""Redo only the X layer of an already published page.

For a day when the news build published but the X fetch failed (21/11/2026:
twitterapi.io search down during the morning build, so the pages went out with
almost no posts). Runs the same steps as run.py stages 1 (X part) and 6 -
fetch, drop replies, collapse duplicates, Qwen gloss + relevance, Jev
attachment - against the stories ALREADY on web/data/<country>.json, and
rewrites only their `posts`, the page's `voices` and the x_* stats. Stories,
their order and everything else on the page stay as published.

X NEWS sources (Iraq's @AlArabiya_Iraq) are skipped: their posts become
stories, which needs a full build. Only the commentary accounts are redone.

The page is written only if every step completed: no account failed, every
post was triaged, every eligible post was scored. Otherwise it is left as it
was (reviewed with Codex, bridge thread x-outage-2111-cause). Caches go to a
throwaway folder, never pipeline/cache, so the build's own X cache (which
also holds the news-source posts) is not touched.

The window is the last `window_hours` from NOW, not from the morning build.

Costs money even with --dry-run (twitterapi.io: 15 credits per search call,
also when empty; Qwen; Jev - a few cents per country). Run:
  python3 pipeline/refresh_x.py morocco [--dry-run] [--require-accounts N]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
import label  # noqa: E402
import x_attach  # noqa: E402
import x_fetch  # noqa: E402

WEB_DATA = ROOT.parent / "web" / "data"
X_STATS = ("x_posts", "x_attached", "x_unattached")


def _without_x(page: dict) -> dict:
    """The page minus every field this script may change."""
    p = copy.deepcopy(page)
    for s in p["stories"]:
        s.pop("posts", None)
    p.pop("voices", None)
    for k in X_STATS:
        p["stats"].pop(k, None)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("country")
    ap.add_argument("--dry-run", action="store_true",
                    help="do everything (and pay) but do not write the page")
    ap.add_argument("--require-accounts", type=int, default=0, metavar="N",
                    help="recovery check: stop unless at least N accounts returned "
                         "posts (fewer = search suspected broken, not a quiet day)")
    args = ap.parse_args()
    country = args.country

    cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
    news = [s["handle"] for s in cfg["sources"]
            if s.get("method") == "x" and s.get("active", True)]
    if news:
        print(f"{country}: X news source(s) {news} skipped - their posts need a full build")
    x_accounts = [a for a in cfg.get("x_accounts", []) if a.get("active", True)]
    if not x_accounts:
        sys.exit(f"{country}: no X accounts configured")

    page_path = WEB_DATA / f"{country}.json"
    original = page_path.read_text()
    page = json.loads(original)
    if page.get("country") != country:
        sys.exit(f"{page_path} is for {page.get('country')!r}, not {country}")
    stories = page["stories"]
    window = int(page.get("window_hours") or 36)
    print(f"{country}: page of {page['digest_date']} ({len(stories)} stories), "
          f"{sum(len(s.get('posts') or []) for s in stories)} posts attached, "
          f"{len(page.get('voices') or [])} voices before")

    scratch = Path(tempfile.mkdtemp(prefix=f"refresh-x-{country}-"))
    terms = cfg.get("x_topic_terms") or []
    posts = x_fetch.fetch_accounts(
        [{**a, "topic_terms": terms} if a.get("topic_filter") and terms else a
         for a in x_accounts],
        window,
        cache_path=scratch / "x-posts.json",
    )
    lr = x_fetch.LAST_RUN
    if lr.get("outage") or lr.get("credits_exhausted") or lr.get("errors"):
        sys.exit(f"X fetch incomplete (outage={lr.get('outage')}, "
                 f"credits_exhausted={lr.get('credits_exhausted')}, "
                 f"errors={lr.get('errors')}); page left as it was")
    returning = sorted({p["handle"] for p in posts})
    print(f"       x: {lr.get('bought')} post(s) bought; {len(returning)} of "
          f"{len(x_accounts)} accounts have posts in the window: {', '.join(returning)}")
    if len(returning) < args.require_accounts:
        sys.exit(f"only {len(returning)} accounts returned posts (need "
                 f"{args.require_accounts}): search suspected broken; page left as it was")
    if not posts:
        sys.exit("no posts in the window; nothing to add, page left as it was")
    posts, n_replies = x_fetch.drop_replies(posts)
    print(f"       x: dropped {n_replies} replies to other people, {len(posts)} own posts left")
    posts, _ = x_fetch.collapse_duplicates(posts)
    print(f"       x: {len(posts)} posts after collapsing")

    # Stage 6, against the published stories: their English headline is the
    # label, their articles the cluster (for the live-blog exclusion).
    labels = [{"headline_en": s.get("headline_en")} for s in stories]
    clusters = [s.get("articles") or [] for s in stories]
    verdicts = label.triage_posts(
        posts, cache_path=scratch / "x-triage.json",
        effort="medium", country=country, cfg=cfg)
    # Every post needs a valid level, and every post that is kept needs a
    # gloss - a kept post without one would skip scoring and land in voices.
    bad = [p["id"] for p, v in zip(posts, verdicts)
           if not v or v.get("beat_relevance") not in label.BEAT_LEVELS
           or (v.get("beat_relevance") not in x_attach.DROP_LEVELS
               and not (v.get("gloss_en") or "").strip())]
    if bad:
        sys.exit(f"{len(bad)} of {len(posts)} posts not (validly) triaged; "
                 "page left as it was")
    for post, verdict in zip(posts, verdicts):
        post["gloss_en"] = verdict.get("gloss_en")
        post["beat_relevance"] = verdict.get("beat_relevance")

    eligible = [p for p in posts if p.get("beat_relevance") not in x_attach.DROP_LEVELS]
    scored = x_attach.score_posts(posts, clusters, labels) if eligible else None
    if eligible:
        if not scored:
            sys.exit("attachment scoring unavailable (embeddings or Jev); page left as it was")
        st = scored["stats"]
        print(f"       x-attach: {st['posts']} posts, {st['calls']} Jev calls, "
              f"{st['failed']} failed, ${st['cost_usd']}, {st['seconds']}s")

        def complete(rows) -> bool:
            # Jev can answer without a probability (junkgate accepts it), which
            # x_attach stores as None: that is not a score.
            return bool(rows) and all(
                isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for _, v in rows)
        unscored = [p["id"] for p in eligible if not complete(scored["scores"].get(p["id"]))]
        if st["failed"] or unscored:
            sys.exit(f"{len(unscored)} eligible posts not fully scored ({st['failed']} Jev "
                     "failures); page left as it was")
    attachments, residue = x_attach.attach_posts(posts, labels, scored)

    new = copy.deepcopy(page)
    for i, s in enumerate(new["stories"]):
        s["posts"] = [x_attach.render_post(p) for p in attachments.get(i, [])]
    new["voices"] = [x_attach.render_post(p) for p in residue]
    new["stats"].update(
        x_posts=len(posts),
        x_attached=sum(len(v) for v in attachments.values()),
        x_unattached=len(residue))
    dropped = sum(1 for p in posts if p.get("beat_relevance") in x_attach.DROP_LEVELS)
    print(f"       {len(posts)} posts: {dropped} off-beat, "
          f"{new['stats']['x_attached']} attached to stories, {len(residue)} voices")
    for i, rows in sorted(attachments.items()):
        for p in rows:
            print(f"         [{stories[i]['headline_en'][:70]}] <- @{p['handle']}: "
                  f"{(p.get('gloss_en') or '')[:80]}")
    for p in residue:
        print(f"         [voice] @{p['handle']}: {(p.get('gloss_en') or '')[:100]}")

    if _without_x(new) != _without_x(page):
        sys.exit("BUG: fields other than the X layer changed; page left as it was")
    if args.dry_run:
        print("       dry run: page not written")
        return
    # Same serialisation as run.py, so the diff is only the X layer; replaced
    # atomically so a crash cannot leave half a page.
    tmp = page_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(new, ensure_ascii=False, indent=2))
    os.replace(tmp, page_path)
    print(f"       wrote {page_path}")


if __name__ == "__main__":
    main()
