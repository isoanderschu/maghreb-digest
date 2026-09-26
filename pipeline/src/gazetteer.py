"""Look up canonical Latin spellings of Arabic place and institution names.

The failure this fixes: a model asked to translate تبسة guesses the vowels
phonetically ("Tafessa") because Arabic omits short vowels - it is a fact it
cannot know, not a fluency lapse. So we do not ask it to guess; we look the name
up in an authoritative gazetteer (GeoNames locations + curated government terms,
see pipeline/gazetteer/) and hand the model the answer inline. Terminology-aware
prompting: match only the names present in a batch and inject just those, rather
than dumping the whole table into every call.

`match()` returns {arabic_surface: english}, which the caller drops into the
triage payload so the model sees "تبسة -> Tébessa" beside the headline.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_GAZ = Path(__file__).parent.parent / "gazetteer" / "gazetteer.json"

# country slug -> which entry scopes apply. `None` scope entries (shared gov
# vocabulary) apply everywhere; a country's own code applies to it. EH (Western
# Sahara) locations are folded into Morocco, where that news runs.
_SCOPES = {
    "morocco": {"MA", "EH", None},
    "algeria": {"DZ", None},
    "tunisia": {"TN", None},
    "iraq": {"IQ", None},
}

# Arabic surface forms that are also everyday words, so a substring hit is more
# likely the word than the place: جامعة is "university" far more often than the
# Algerian town Djamaa. Excluded from matching rather than risk telling the model
# to translate "university" as a town. Grow this as collisions are found.
_STOPWORDS = {
    "جامعة",   # university (also a DZ commune)
    "الجامعة",
    "الوادي",  # the valley/river (also El Oued) - too common bare
    "القصر",   # the palace (also Ksar-* places)
    "المرسى",  # the port/marina (also several coastal towns)
    "الحرة",   # the free (f.) - collides oddly
    "سوق",     # market (also Souk-* places)
    # COUNTRY/CAPITAL HOMONYMS. In Arabic the country and its capital share a
    # name, and GeoNames only carries the city, so the hint actively misleads:
    # measured on a real day, "12 دولة بينها الجزائر" ("12 countries including
    # ALGERIA") was being told to render it "Algiers", 10 times over. The model
    # knows both readings perfectly well on its own, so the hint is pure risk.
    "الجزائر",  # Algeria / Algiers
    "تونس",     # Tunisia / Tunis
    "المغرب",   # Morocco / the Maghreb
    "العراق",   # Iraq
    "رباط",     # bare: "bond/tie"; the city is الرباط
    # Common words that are also a name somewhere, found in the 2026-09-26
    # A/B on real DZ/TN/MA headlines (Codex 012). Full phrases that contain
    # them ("ولاية الخميس ...") still match; only the bare word is dropped.
    "الخميس",   # Thursday (also Khemis Miliana)
    "خميس",
    "الأولى",   # "the first" (was hinting First Lady of Tunisia)
    "التونسي",  # "Tunisian" (was hinting Tunisian Presidential Security)
    "التونسية",
    "الجزائري",
    "الجزائرية",
    "المغربي",
    "المغربية",
    "عزيز",     # a given name / "dear"
    "لحمر",     # "the red"
    "العلا",    # "height"
    "فوار",
}

# Bare words that are a real place in one country but an ordinary word in
# another: الجديدة is El Jadida in Morocco, "the new" in a Tunisian headline.
_STOPWORDS_BY_COUNTRY = {
    "tunisia": {"الجديدة"},
    "algeria": {"الجديدة"},
}

# Part of the cache key (see version()): changing HOW names are matched must
# relabel headlines exactly as rebuilding the data does.
MATCH_POLICY = "2026-09-26: whole Arabic words with proclitics; stopwords v2; no ' City'; _EN_FIX v1"

_AR = "\u0600-\u06FF"

_entries: list[dict] | None = None


def _load() -> list[dict]:
    global _entries
    if _entries is None:
        try:
            _entries = json.loads(_GAZ.read_text(encoding="utf-8"))
        except OSError:
            _entries = []
    return _entries


def match(titles: list[str], country: str | None) -> dict[str, str]:
    """Canonical English for every gazetteer name occurring in these titles.

    Substring match on the Arabic surface forms. Longest forms first, so a
    headline carrying "ولاية تلمسان" resolves the full phrase and its bare
    "تلمسان" both map to the same answer without conflicting. Cross-country names
    are allowed only for the shared government vocabulary; place names are scoped
    to the country to avoid a coincidental collision pulling in a foreign town.
    """
    entries = _load()
    if not entries:
        return {}
    scope = _SCOPES.get(country or "", {None})
    stop = _STOPWORDS | _STOPWORDS_BY_COUNTRY.get(country or "", set())
    blob = "\n".join(t for t in titles if t)
    found: dict[str, str] = {}
    # Longest Arabic key first: "مجلس النواب العراقي" before "مجلس النواب".
    pairs = sorted(
        (
            (ar, _english(e))
            for e in entries
            if e["country"] in scope
            for ar in e["ar"]
            if ar not in stop
        ),
        key=lambda p: -len(p[0]),
    )
    for ar, en in pairs:
        if len(ar) < 3 or ar not in blob:
            continue
        # A whole word, allowing the attached proclitics و ف ب ل ك in front
        # ("بباتنة", "وسطيف"). A bare substring hinted Igli inside إقليم.
        if re.search(rf"(?<![{_AR}])[وفبلك]{{0,2}}{re.escape(ar)}(?![{_AR}])", blob):
            found.setdefault(ar, en)
    return found


# GeoNames English labels that no current headline uses: colonial-era or
# transliterated forms. The French label is the one the press writes.
_EN_FIX = {
    "Jijelli": "Jijel",
    "Mazaghan": "El Jadida",
    "Mogador": "Essaouira",
    "Aryanah": "Ariana",
    "El Goléa": "El Menia",
    "Masakin": "M'saken",
}


def _english(entry: dict) -> str:
    """GeoNames labels some seats "Batna City"; headlines say Batna."""
    en = _EN_FIX.get(entry["en"], entry["en"])
    if entry.get("type") == "city" and en.endswith(" City"):
        en = en[: -len(" City")]
    return en


def version() -> str:
    """Short hash of the gazetteer file, for the label cache key: rebuilding the
    gazetteer must invalidate every cached headline that could have used it."""
    try:
        import hashlib
        return hashlib.sha256(_GAZ.read_bytes() + MATCH_POLICY.encode()).hexdigest()[:8]
    except OSError:
        return "none"
