"""Research: longer-form analysis, per country, never matched to news stories.

Two sources: Jeune Afrique (Morocco, Algeria, Tunisia) with no AI, described
first, and the Al-Bayan Center (Iraq), described above `bayan_center`.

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

import llm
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


# AL-BAYAN CENTER: an Iraqi think tank publishing about 29 pieces a month in
# Arabic (measured 2026-10-31 over 12 months). Tonio wants only its studies and
# analyses, about 15 a month, and only those in Iraq's context, not just those
# with Iraq in the title (94 of 175). So:
#   1. Its own categories separate studies from events, opinion and translations.
#   2. Qwen, the cheap model, reads each new title and abstract once, translates
#      the title and says whether the piece concerns Iraq. The answer is cached:
#      a piece costs one small call in its life. Its robots.txt allows all this.
# The English site carries about 5 pieces a month, half of them news: not used.
BAYAN = "https://www.bayancenter.org/wp-json/wp/v2"
READER = "https://r.jina.ai/"
BAYAN_BATCH = 6
BAYAN_ABSTRACT = 1200
BAYAN_STUDY = {"قسم الأبحاث", "تحليلات", "أوراق السياسات", "أوراق بحثية", "أوراق تقدير موقف",
               "مكتبة البيان", "تقارير", "إصدارات"}
BAYAN_NOT = {"اخبار المركز", "نشاطات المركز", "ندوات", "ورش عمل", "مؤتمرات", "مشاركات", "تدريب",
             "مقالات الرأي", "واحة البيان", "راصد البيان", "ترجمات", "دراسات مترجمة"}
BAYAN_TYPES = [("أوراق السياسات", "Policy paper"), ("أوراق تقدير موقف", "Position paper"),
               ("أوراق بحثية", "Research paper"), ("تحليلات", "Analysis"),
               ("مكتبة البيان", "Book"), ("تقارير", "Report")]
BAYAN_SYSTEM = """You receive studies from an Iraqi think tank, in Arabic. For each one return:
- title_en: a faithful English translation of the title. Keep names and figures; add nothing.
- iraq: true if the study concerns Iraq. That means Iraqi politics, economy, society, law or \
security, or a regional or international question that the study treats through Iraq's \
position, interests or consequences for Iraq. false if it is about another country or a \
global subject and Iraq is absent or mentioned only in passing.
Judge from the title and the abstract together. Return every id exactly once."""
BAYAN_SCHEMA = {
    "type": "object",
    "properties": {"studies": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "title_en": {"type": "string"},
                       "iraq": {"type": "boolean"}},
        "required": ["id", "title_en", "iraq"],
        "additionalProperties": False,
    }}},
    "required": ["studies"],
    "additionalProperties": False,
}


def _text(fragment: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment or ""))).strip()


def _bayan_json(path: str):
    """One API answer: direct first, then through the reader that reaches
    publishers refusing data-centre networks (see fetch._wp_bytes)."""
    url = f"{BAYAN}/{path}"
    for full, extra in ((url, {}), (READER + url, {"X-Return-Format": "text"})):
        for attempt in range(2):
            try:
                req = urllib.request.Request(full, headers={**HEADERS, **extra})
                with urllib.request.urlopen(req, timeout=40) as r:
                    return json.loads(r.read().decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001 - research is optional
                time.sleep(3 * (attempt + 1))
    return None


def _bayan_read(posts: list[dict]) -> dict[str, dict]:
    """English title and the Iraq verdict for new studies. A study the model
    failed on stays out of this run and is asked again in the next."""
    out: dict[str, dict] = {}
    for i in range(0, len(posts), BAYAN_BATCH):
        batch = posts[i:i + BAYAN_BATCH]
        data = llm.complete_json(
            system=BAYAN_SYSTEM,
            payload=[{"id": str(p["id"]), "title": _text(p["title"]["rendered"]),
                      "abstract": _text(p.get("content", {}).get("rendered"))[:BAYAN_ABSTRACT]}
                     for p in batch],
            schema=BAYAN_SCHEMA,
            max_tokens=1200,
            tag="research",
        )
        known = {str(p["id"]) for p in batch}
        for row in (data or {}).get("studies", []):
            if row.get("id") in known and (row.get("title_en") or "").strip():
                out[row["id"]] = {"title_en": row["title_en"].strip(), "iraq": bool(row.get("iraq"))}
    return out


def bayan_center(days: int, cache_path: Path | None) -> list[dict]:
    """Al-Bayan's studies on Iraq from the last `days` days."""
    after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    cats = _bayan_json("categories?per_page=100&_fields=id,name")
    posts = _bayan_json("posts?per_page=50&_fields=id,date_gmt,link,title,excerpt,content,categories"
                        f"&after={after}")
    if not isinstance(cats, list) or not isinstance(posts, list):
        print("       research: bayancenter.org unreachable")
        return []
    names = {c["id"]: c["name"] for c in cats}
    studies = []
    for p in posts:
        labels = {names.get(i) for i in p.get("categories") or []}
        if labels & BAYAN_STUDY and not labels & BAYAN_NOT:
            studies.append((p, labels))

    cache: dict = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except ValueError:
            cache = {}
    new = [p for p, _ in studies if str(p["id"]) not in cache]
    cache.update(_bayan_read(new) if new else {})

    out = []
    for p, labels in studies:
        read = cache.get(str(p["id"]))
        if not read or not read["iraq"]:
            continue
        out.append({
            "id": f"bayan-{p['id']}",
            "source": "Al-Bayan Center",
            "title": read["title_en"],
            "summary": _text(p["excerpt"]["rendered"]).removesuffix("[…]").strip()[:320],
            "published_at": p["date_gmt"] + "+00:00",
            "url": p["link"],
            "type": next((label for key, label in BAYAN_TYPES if key in labels), "Study"),
            "free": True,
        })
    out.sort(key=lambda r: r["published_at"], reverse=True)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        live = {str(p["id"]) for p in posts}
        cache_path.write_text(json.dumps(
            {k: v for k, v in cache.items() if k in live}, ensure_ascii=False))
    print(f"       research: Al-Bayan: {len(posts)} posts, {len(studies)} studies, "
          f"{len(new)} read by the model, {len(out)} on Iraq in the last {days} days")
    return out


def collect(cfg: dict, country: str, cache_dir: Path) -> list[dict]:
    items: list[dict] = []
    for src in cfg.get("research") or []:
        if src.get("source") == "jeune_afrique":
            items += jeune_afrique(src["section"], int(src.get("days", 10)),
                                   cache_dir / f"research-ja-{country}.json")
        elif src.get("source") == "bayan_center":
            items += bayan_center(int(src.get("days", 15)),
                                  cache_dir / f"research-bayan-{country}.json")
    return items
