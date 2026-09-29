"""Structural junk filtering.

These are NOT topic filters. Every pattern here targets an artefact of how the
feed is produced - a daily template, a broadcaster's programme grid, a section
index page that leaked into a search feed - not what a story is about.

That distinction matters because topic keywords misfire badly in this corpus.
Measured on a real Morocco day: حفل means both "party" and "ceremony", so the
King's allegiance ceremony scored as entertainment; "recettes" is both "recipes"
and "revenues", so tourism revenue data scored as lifestyle. Everything below
was checked for 100% precision against a 302-article sample before being added.
"""
from __future__ import annotations

import re

# Daily bulletins republished from a fixed template. They never carry an
# argument and would otherwise rank well, because every outlet runs one.
WEATHER = re.compile(
    r"(les temp[ée]ratures (attendues|pr[ée]vues)"
    r"|le temps qu.il fera"
    r"|alerte m[ée]t[ée]o"
    r"|bulletin m[ée]t[ée]o"
    r"|pr[ée]visions m[ée]t[ée]o"
    r"|m[ée]t[ée]o\s*[.:]"
    r"|نشرة إنذارية"
    r"|أحوال الطقس"
    r"|درجات الحرارة المرتقبة"
    r"|توقعات (الطقس|طقس)"
    r"|الأحوال الجوية)",
    re.I,
)

# Heat-wave and shower bulletins name a day or a day range - that is the
# forecast signature. A CONJUNCTION, because "vague de chaleur" also appears in
# real stories (deaths, power cuts, crop damage) that she should see; only the
# dated forecast form is routine.
FORECAST_WINDOW = re.compile(
    r"(vague de chaleur|averses orageuses|temps chaud|chergui"
    r"|موجة حرارة|أمطار رعدية|طقس اليوم)"
    r"(?=.*(lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche"
    r"|jusqu.[aà]|de \w+ [aà] \w+|ce week-end"
    r"|الاثنين|الثلاثاء|الأربعاء|الخميس|الجمعة|السبت|الأحد|اليوم|غدا))",
    re.I | re.S,
)

# Twice-daily market open/close bulletins. Same class as weather: one template
# republished every session. Deliberately a CONJUNCTION - the index name plus a
# session verb - so a real story about the exchange (a listing, a suspension, a
# scandal) is not swallowed with the routine.
MARKET_BULLETIN = re.compile(
    r"(bourse de casablanca|\bmasi\b|بورصة الدار البيضاء|مؤشر مازي"
    r"|bourse de tunis|\bbvmt\b|tunindex|بورصة تونس|توننداكس"
    r"|bourse d.alger|بورصة الجزائر)"
    r"(?=.*(d[ée]marre|finit|cl[ôo]ture|ouvre|termine|en hausse|en baisse"
    r"|dans le (vert|rouge)|يفتتح|يختتم|يغلق|ارتفاع|انخفاض))",
    re.I | re.S,
)

# Broadcaster programme grid entries, e.g. "MEDI1 LA MATINALE". Case-SENSITIVE:
# an earlier version used re.I and swallowed two real TelQuel headlines.
TV_LISTING = re.compile(r"^[A-Z0-9][A-Z0-9 '\-·:]{7,}$")

# Section and pagination pages that Google News indexes alongside articles:
# "Art-et-culture - Page 770", "إقتصاد - Page 700", "- SNRTnews".
INDEX_PAGE = re.compile(r"(\bPage\s+\d+\b|^\s*[-–—]\s*\S+\s*$|^Archives (des?|du) )")

# A real headline is a sentence. Bare section names ("مجتمع", "رياضة") arrive as
# titles from search-derived feeds.
#
# Scoped to search-derived sources on purpose. Every observed too_short /
# index_page / tv_listing drop came from a Google News feed, which indexes an
# outlet's section and pagination pages alongside its articles. A publisher's
# own RSS never does that - and Arabic headlines are compact, so a global
# 22-character floor would risk deleting real short ones like "استقالة الوزير".
MIN_TITLE_CHARS = 22

# Video is NOT filtered here, deliberately. Medi1 publishes nothing but video,
# so a video ban silences a whole source - and what actually made its output
# unwanted was never the format, it was the content: 20 of 24 items were world-
# service wire footage (Gaza, Ukraine, Ebola, UK harvests) with no Moroccan
# connection at all. That is a relevance judgement, and it belongs in the beat
# brief in label.py, where "another country's news with no Moroccan involvement"
# is now off_beat. Format is not a proxy for relevance.
REASONS = ("weather", "market_bulletin", "tv_listing", "index_page", "too_short")


def country_patterns(cfg: dict | None) -> list[tuple[str, re.Pattern]]:
    """A country's own title filters (`title_filters` in config/<country>.yml):
    {reason: regex}. For templates that only one country's outlets produce -
    Iraq's daily dollar and gold rate reports - so the shared patterns above,
    tuned on Maghreb feeds, stay untouched. Free, and before any paid call."""
    out = []
    for reason, rx in ((cfg or {}).get("title_filters") or {}).items():
        parts = rx if isinstance(rx, list) else [rx]
        out.append((reason, re.compile("|".join(f"(?:{r})" for r in parts), re.I | re.S)))
    return out


def junk_reason(item: dict, pre_enrich: bool = False,
                extra: list[tuple[str, re.Pattern]] | None = None) -> str | None:
    """Why this item is not a news story, or None if it looks like one.

    `pre_enrich` guards a real trap: sitemap sources legitimately arrive with an
    EMPTY title, because the title is read from og:title during enrichment.
    Judging those before enrichment deleted L'Économiste in its entirety - a
    whole source vanishing silently. Empty titles are therefore deferred to the
    post-enrichment pass rather than dropped.
    """
    title = (item.get("title") or "").strip()
    if not title:
        return None if pre_enrich else "too_short"

    for reason, rx in extra or []:
        if rx.search(title):
            return reason
    # Recurring templates from publishers' own feeds, so these are global.
    if WEATHER.search(title):
        return "weather"
    if MARKET_BULLETIN.search(title):
        return "market_bulletin"
    if FORECAST_WINDOW.search(title):
        return "weather"

    # The rest are search-feed artefacts only. Specific reasons are checked
    # before the length fallback so the audit log says *why*, not just "short".
    if item.get("via_gnews"):
        if INDEX_PAGE.search(title):
            return "index_page"
        if TV_LISTING.match(title):
            return "tv_listing"
        if len(title) < MIN_TITLE_CHARS:
            return "too_short"
    return None


def partition(
    items: list[dict], pre_enrich: bool = False,
    extra: list[tuple[str, re.Pattern]] | None = None,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Split into (kept, {reason: dropped}). Nothing is discarded silently."""
    kept: list[dict] = []
    dropped: dict[str, list[dict]] = {r: [] for r in REASONS}
    for r, _ in extra or []:
        dropped.setdefault(r, [])
    for it in items:
        reason = junk_reason(it, pre_enrich=pre_enrich, extra=extra)
        if reason:
            dropped[reason].append(it)
        else:
            kept.append(it)
    return kept, {k: v for k, v in dropped.items() if v}
