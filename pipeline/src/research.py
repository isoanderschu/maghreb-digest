"""Research: longer-form analysis from Jeune Afrique, per country, no AI.

Jeune Afrique is one pan-African magazine (Paris), not one per country, and it
is mostly analysis rather than news. Scanned 2026-09-28: of the articles on its
Morocco page, 27 of 30 were subscriber-only analysis, explainers and background
pieces ("Analyse", "Décryptage", "Récit"); the free ones are AFP wire copy. It
publishes about one Morocco piece a day, a few a week on Algeria and fewer on
Tunisia - so a 48-hour news window would lose almost all of it, and these
pieces stay worth reading for a week or more. They get their own section with
a 10-day window (Tonio, 2026-09-29) and are NOT matched to news stories.

How, with no model:
  1. The country page (jeuneafrique.com/pays/maroc/) IS the country
     assignment: every article listed in its country blocks belongs to it. The
     site-wide "most read" / "top story" boxes above those blocks are skipped.
  2. Each article not seen before is opened once for its JSON-LD metadata:
     date, headline, one-sentence summary, type keywords, free or not. The
     paywalled text itself is never read. Results are cached per country, so a
     day costs three page loads plus one request per new article (~1-3).

Their RSS feed is not used: it has no country labels. Their robots.txt allows
/pays/ and article pages (it forbids /*/feed and AI crawlers); none of this
content goes through a model - only title, their own summary, date and link.
"""
from __future__ import annotations

import html
import json
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fetch import HEADERS

BASE = "https://www.jeuneafrique.com"
PAUSE = 1.0          # between article requests - be a polite reader
# Post ids are time-ordered (~430 a day in September 2026). Cards whose id is
# far below the newest one on the page are evergreen teasers from months ago;
# skipping them avoids opening old articles only to discard them by date.
ID_SLACK = 12_000    # ~4 weeks

# Keyword -> label shown to the reader. First match wins, in this order.
TYPES = [
    ("Enquête", "Investigation"),
    ("Analyse", "Analysis"),
    ("Décryptage", "Explainer"),
    ("Récit", "Background"),
    ("Entretien", "Interview"),
    ("Interview", "Interview"),
    ("Portrait", "Portrait"),
    ("Tribune", "Opinion"),
    ("Chronique", "Opinion"),
    ("Éditorial", "Opinion"),
    ("Jeune Afrique avec AFP", "News (AFP)"),
    ("AFP", "News (AFP)"),
    ("Actualité", "News"),
]

_CARD = re.compile(r'<article class="thumbnail[^"]*"(.*?)</article>', re.S)
_LINK = re.compile(r'href="(https://www\.jeuneafrique\.com/(\d{6,8})/[a-z-]+/[^"]+)"')
_LDJSON = re.compile(r'<script type="application/ld\+json">(.*?)</script>', re.S)


def _get(url: str, tries: int = 3) -> str | None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - research is optional; never break a build
            time.sleep(3 * (attempt + 1))
    return None


def _country_cards(page: str) -> list[tuple[int, str]]:
    """(id, url) of the articles in the page's own country blocks.

    The page header carries site-wide boxes (the search dropdown's most read
    articles, about Guinea, Senegal, Cameroon...) identical on every country
    page. Everything after the header - the country's hub blocks, its teaser
    grid and its dated list - belongs to the country.
    """
    start = page.find("</header>")
    if start < 0:
        return []
    out: dict[int, str] = {}
    for m in _CARD.finditer(page, start):
        link = _LINK.search(m.group(1))
        if link:
            out.setdefault(int(link.group(2)), link.group(1))
    return list(out.items())


def _metadata(url: str) -> dict | None:
    page = _get(url)
    if not page:
        return None
    for block in _LDJSON.findall(page):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        nodes = data if isinstance(data, list) else data.get("@graph", [data])
        for node in nodes:
            if isinstance(node, dict) and "Article" in str(node.get("@type")):
                keywords = node.get("keywords") or []
                if isinstance(keywords, str):
                    keywords = [k.strip() for k in keywords.split(",")]
                kind = next((label for key, label in TYPES
                             if any(key == k or (key == "AFP" and "AFP" in k)
                                    for k in keywords)), None)
                summary = html.unescape(node.get("description") or "")
                summary = re.sub(r"\s*[–-]\s*Jeune Afrique\s*$", "", summary).strip()
                return {
                    "title": html.unescape(node.get("headline") or "").strip(),
                    "summary": summary,
                    "published_at": node.get("datePublished"),
                    "type": kind,
                    "free": str(node.get("isAccessibleForFree")).lower() == "true",
                }
    return None


def jeune_afrique(section: str, days: int, cache_path: Path | None) -> list[dict]:
    """Jeune Afrique articles on one country from the last `days` days."""
    page = _get(f"{BASE}/pays/{section}/")
    if not page:
        print(f"       research: jeuneafrique.com/pays/{section} unreachable")
        return []
    cards = _country_cards(page)
    cache: dict = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except ValueError:
            cache = {}

    newest = max((i for i, _ in cards), default=0)
    fetched = 0
    for pid, url in cards:
        if str(pid) in cache or pid < newest - ID_SLACK:
            continue
        meta = _metadata(url)
        fetched += 1
        if meta:
            cache[str(pid)] = {**meta, "url": url}
        time.sleep(PAUSE)

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for pid, url in cards:
        meta = cache.get(str(pid))
        if not meta or not meta.get("published_at"):
            continue
        try:
            when = datetime.fromisoformat(meta["published_at"])
        except ValueError:
            continue
        if when >= cutoff:
            out.append({"id": f"ja-{pid}", "source": "Jeune Afrique", **meta})
    out.sort(key=lambda r: r["published_at"], reverse=True)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep only what is still on the page; the page is the source of truth.
        live = {str(pid) for pid, _ in cards}
        cache_path.write_text(json.dumps(
            {k: v for k, v in cache.items() if k in live}, ensure_ascii=False))
    print(f"       research: Jeune Afrique /pays/{section}: {len(cards)} on page, "
          f"{fetched} opened, {len(out)} in the last {days} days")
    return out


def collect(cfg: dict, country: str, cache_dir: Path) -> list[dict]:
    items: list[dict] = []
    for src in cfg.get("research") or []:
        if src.get("source") == "jeune_afrique":
            items += jeune_afrique(src["section"], int(src.get("days", 10)),
                                   cache_dir / f"research-ja-{country}.json")
    return items
