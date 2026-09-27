#!/usr/bin/env python3
"""Source audit: what each outlet actually delivers, measured from where it runs.

    python pipeline/audit_sources.py algeria [--window 48] [--out DIR]

Run it on a GitHub runner (.github/workflows/audit-sources.yml), not a laptop:
several publishers answer residential IPs and block datacenter ones, which is
the whole reason the Morocco sources needed fallbacks and a browser.

Per source (active AND paused ones), no LLM calls:
  - primary method alone: items in the window, or why it returned nothing
  - configured fallback alone, if any
  - Google News as an alternative route: how many items `site:<domain>` has
  - a 403'd feed retried through Chromium (does a real browser get the XML?)
  - what production intake keeps after the fetch-time section filter
  - after enrichment: Google News links resolved to the publisher, section
    known, description, image
  - for Google News sources read title-only: would the page itself answer,
    plainly or via Chromium, and does it carry an articleSection?
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import browser  # noqa: E402
import enrich  # noqa: E402
import fetch as F  # noqa: E402


def _count(source: dict, window: int) -> tuple[list[dict], str | None]:
    try:
        items = F.fetch_source(source, window)
    except Exception as exc:  # noqa: BLE001
        return [], f"ERROR {type(exc).__name__}: {exc}"[:120]
    return items, None


def _domain(source: dict) -> str | None:
    url = source.get("url") or ""
    if not url and source.get("query", "").startswith("site:"):
        return source["query"][5:].split("/")[0]
    host = urlparse(url).netloc
    return host[4:] if host.startswith("www.") else host or None


def _feed_via_browser(url: str) -> str:
    if not browser.available():
        return "no browser"
    body = browser.fetch_bytes(url)
    if body is None:
        return "browser failed"
    raw = body.decode("utf-8", "replace")
    n = len(feedparser.parse(body).entries) or len(re.findall(r"<loc>", raw)) \
        or (len(raw) > 2 and raw.lstrip()[:1] in "[{" and raw.count('"link"'))
    return f"browser OK, {n} entries" if n else f"browser 200, {len(raw)} bytes, no entries"


def _page_probe(urls: list[str]) -> str:
    plain = brw = sec = 0
    for u in urls:
        h = enrich._fetch_html(u)
        if h and not enrich._is_challenge(h):
            plain += 1
        else:
            h = browser.fetch(u) if browser.available() else None
            if h and not browser._is_challenge(h[:4000]):
                brw += 1
        if h and ('"articleSection"' in h or 'article:section' in h):
            sec += 1
    return f"{len(urls)} pages: plain {plain}, browser-only {brw}, with section {sec}"


def audit(country: str, window: int) -> list[dict]:
    cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
    gl = cfg.get("country_code", "MA")
    rows = []
    for s in cfg["sources"]:
        if s["method"] == "x":
            # An X account read as a news source (Iraq's @AlArabiya_Iraq): no
            # site to audit; its volume is in the digest's own fetch log.
            print(f"--- {s['id']}: X news source, not audited here", flush=True)
            continue
        row: dict = {"id": s["id"], "name": s["name"], "active": s.get("active", True),
                     "method": s["method"], "fallback": s.get("fallback_method"),
                     "lang": s.get("lang"), "browser_cfg": bool(s.get("browser"))}
        print(f"--- {s['id']}", flush=True)

        prim = {k: v for k, v in s.items() if k != "fallback_method"}
        items, err = _count(prim, window)
        row["primary"] = len(items)
        row["primary_note"] = err or (None if items else F._diagnose(prim))

        if s.get("fallback_method"):
            fb = {**prim, "method": s["fallback_method"]}
            fb_items, err = _count(fb, window)
            row["fallback_n"] = len(fb_items)

        dom = _domain(s)
        if s["method"] != "gnews" and dom:
            g = {"id": s["id"] + "_gn", "name": s["name"], "method": "gnews",
                 "query": f"site:{dom}", "hl": s.get("hl") or ("ar" if s.get("lang") == "ar" else "fr"),
                 "gl": gl, "alignment": s.get("alignment", "independent"), "lang": s.get("lang")}
            gi, _ = _count(g, window)
            row["gnews_alt"] = len(gi)

        note = row.get("primary_note") or ""
        if s["method"] != "gnews" and ("HTTP 403" in note or "Cloudflare" in note) and s.get("url"):
            row["feed_via_browser"] = _feed_via_browser(s["url"])

        # Production intake: fallback included, fetch-time section filter applied.
        live = {**s, "active": True}
        kept, _ = _count(live, window)
        spec = s.get("sections") or {}
        if spec and not spec.get("feed_template") and (spec.get("exclude") or spec.get("include")):
            unfiltered = {**live, "sections": {**spec, "exclude": [], "include": [], "protect": []}}
            allitems, _ = _count(unfiltered, window)
            row["section_dropped_at_fetch"] = max(0, len(allitems) - len(kept))
        row["kept"] = len(kept)
        row["_items"] = kept
        rows.append(row)

    srcs = cfg["sources"]
    allitems = [it for r in rows for it in r["_items"]]
    print(f"enriching {len(allitems)} items", flush=True)
    enrich.enrich_all(allitems, deadline_seconds=300)
    for r in rows:
        its = r.pop("_items")
        n = len(its) or 1
        gn = [it for it in its if it.get("via_gnews")]
        r["via_gnews"] = len(gn)
        r["resolved"] = sum("news.google." not in (it.get("url") or "") for it in gn)
        def sec(it):
            u = it.get("url") or ""
            return it.get("section") or (None if "news.google." in u else F.url_section(u))
        r["with_section"] = sum(bool(sec(it)) for it in its)
        r["sections_seen"] = Counter(sec(it) for it in its if sec(it)).most_common(8)
        r["with_description"] = sum(
            bool((it.get("summary") or "").strip()) and (it.get("summary") or "").strip() != (it.get("title") or "").strip()
            for it in its)
        r["with_image"] = sum(bool(it.get("image_url")) for it in its)
        r["langs"] = dict(Counter(it.get("lang") for it in its))
        if gn and not r["browser_cfg"]:
            sample = [it["url"] for it in gn if "news.google." not in it["url"]][:4]
            if sample:
                r["page_probe"] = _page_probe(sample)
        _, dropped = F.late_section_gate(its, srcs)
        if dropped:
            r["section_dropped_after_enrich"] = sum(dropped.values())
        r["pct"] = {k: round(100 * r[k] / n) for k in ("with_section", "with_description", "with_image")}
    return rows


def markdown(country: str, rows: list[dict]) -> str:
    out = [f"## {country.title()}", "",
           "| Source | Status | Method | Primary | Fallback | Google News alt | Kept | via GNews (resolved) | Section | Description | Image | Notes |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        notes = []
        if r.get("primary_note"):
            notes.append(r["primary_note"][:70])
        if r.get("feed_via_browser"):
            notes.append("feed via Chromium: " + r["feed_via_browser"])
        if r.get("page_probe"):
            notes.append(r["page_probe"])
        if r.get("section_dropped_at_fetch"):
            notes.append(f"section filter dropped {r['section_dropped_at_fetch']} at fetch")
        if r.get("section_dropped_after_enrich"):
            notes.append(f"section filter would drop {r['section_dropped_after_enrich']} after enrich")
        if r["sections_seen"]:
            notes.append("sections: " + ", ".join(f"{k} {v}" for k, v in r["sections_seen"][:5]))
        method = r["method"] + (" +browser" if r["browser_cfg"] else "")
        out.append(
            f"| {r['name']} | {'active' if r['active'] else 'paused'} | {method} | {r['primary']} | "
            f"{r.get('fallback_n', '–') if r['fallback'] else '–'} | {r.get('gnews_alt', '–')} | {r['kept']} | "
            f"{r['via_gnews']} ({r['resolved']}) | {r['pct']['with_section']}% | {r['pct']['with_description']}% | "
            f"{r['pct']['with_image']}% | {'; '.join(notes).replace('|', '/')} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("country")
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--out", type=Path, default=ROOT / "out")
    a = ap.parse_args()
    rows = audit(a.country, a.window)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"sources-{a.country}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    md = markdown(a.country, rows)
    (a.out / f"sources-{a.country}.md").write_text(md)
    print(md)
    browser.shutdown()


if __name__ == "__main__":
    main()
