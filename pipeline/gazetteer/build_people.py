#!/usr/bin/env python3
"""Build the PEOPLE and PARTIES half of the gazetteer, from Wikipedia.

    python build_people.py

Why this exists: the location gazetteer fixed place names, but the audit of a
real day found the same class of error on POLITICS - أوجار's party "الأحرار"
(the RNI) was rendered "Istiqlal", a different party entirely, and the budget
minister لقجع (Lekjaa) came out as "Loujouq". Those are facts a model cannot
guess from unvowelled Arabic, exactly like the place names.

Source is Wikipedia's langlinks rather than an LLM: an article's Arabic title is
the Arabic Wikipedia's own name for that party or person, and its English title
is the English Wikipedia's. Both are human-maintained, so the mapping is a
lookup with no hallucination risk. Wikidata's SPARQL endpoint would be the
tidier query but has been rate-limited to 1 request/minute during an outage.

Scope is deliberately narrow: parties, and people who hold or held national
office. A comprehensive who's-who would add match cost and collision risk for
names that never reach a headline.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
UA = {"User-Agent": "maghreb-digest-gazetteer/1.0 (https://github.com/isoanderschu/maghreb-digest)"}

# Categories per country: parties, then the offices worth knowing. Kept to
# national-level roles - a full legislature would be thousands of names.
CATEGORIES = {
    "DZ": [
        "Category:Political parties in Algeria",
        "Category:Presidents of Algeria",
        "Category:Prime Ministers of Algeria",
        "Category:Government ministers of Algeria",
    ],
    "MA": [
        "Category:Political parties in Morocco",
        "Category:Prime Ministers of Morocco",
        "Category:Government ministers of Morocco",
        "Category:Moroccan politicians",
    ],
    "TN": [
        "Category:Political parties in Tunisia",
        "Category:Presidents of Tunisia",
        "Category:Prime Ministers of Tunisia",
        "Category:Government ministers of Tunisia",
    ],
    "IQ": [
        "Category:Political parties in Iraq",
        "Category:Presidents of Iraq",
        "Category:Prime Ministers of Iraq",
        "Category:Government ministers of Iraq",
    ],
}

PARTY_HINT = "Political parties"


def _api(**params) -> dict:
    params.setdefault("format", "json")
    params.setdefault("action", "query")
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                return {}
            time.sleep(2 * (attempt + 1))
    return {}


def _members(category: str) -> list[dict]:
    """Every page in a category, with its Arabic and French titles."""
    out, cont = [], {}
    while True:
        d = _api(
            generator="categorymembers",
            gcmtitle=category,
            gcmlimit="500",
            gcmtype="page",
            gcmnamespace="0",
            prop="langlinks",
            lllang="ar",
            lllimit="500",
            **cont,
        )
        pages = (d.get("query") or {}).get("pages") or {}
        for p in pages.values():
            ar = [ll.get("*") for ll in (p.get("langlinks") or []) if ll.get("*")]
            if ar:
                out.append({"en": p["title"], "ar": ar})
        cont = d.get("continue") or {}
        if not cont:
            break
        time.sleep(0.3)
    return out


def _strip_disambiguation(title: str) -> str:
    """"Aziz Akhannouch (politician)" -> "Aziz Akhannouch"."""
    return title.split(" (")[0].strip()


def _resolve(title: str) -> list[str]:
    """The Arabic Wikipedia title(s) for one English article title.

    Follows redirects, so a slightly-off English title still resolves. Returns
    [] when the article has no Arabic version rather than guessing a spelling.
    """
    d = _api(titles=title, prop="langlinks", lllang="ar", lllimit="20", redirects=1)
    pages = (d.get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        for ll in p.get("langlinks") or []:
            if ll.get("*"):
                out.append(_strip_disambiguation(ll["*"]))
    return out


def core_entries() -> list[dict]:
    """The curated high-frequency list, with spellings resolved from Wikipedia.

    The editorial choice of WHO matters is ours; the Arabic spelling is always
    looked up. `aliases_ar` adds the headline short forms Wikipedia has no
    article for ("الأحرار" for the RNI).
    """
    import yaml

    cfg = yaml.safe_load((HERE / "core_names.yml").read_text())
    rows = []
    for cc, groups in cfg.items():
        for kind, items in (("party", groups.get("parties") or []),
                            ("person", groups.get("people") or [])):
            for it in items:
                en = it["en"]
                ar = list(dict.fromkeys(_resolve(en) + (it.get("aliases_ar") or [])))
                if not ar:
                    print(f"    ! no Arabic for {en}")
                    continue
                rows.append({"ar": ar, "en": _strip_disambiguation(en),
                             "fr": _strip_disambiguation(en),
                             "type": kind, "country": cc})
                time.sleep(0.2)
    return rows


def build() -> list[dict]:
    entries: list[dict] = []
    seen: set[tuple] = set()
    for cc, cats in CATEGORIES.items():
        n = 0
        for cat in cats:
            kind = "party" if PARTY_HINT in cat else "person"
            for row in _members(cat):
                en = _strip_disambiguation(row["en"])
                # A list article is not an entity.
                if en.lower().startswith(("list of", "category:", "index of")):
                    continue
                ar = [_strip_disambiguation(a) for a in row["ar"] if len(a) >= 4]
                if not ar:
                    continue
                key = (en, cc)
                if key in seen:
                    continue
                seen.add(key)
                entries.append(
                    {"ar": ar, "en": en, "fr": en, "type": kind, "country": cc}
                )
                n += 1
            time.sleep(0.3)
        print(f"  {cc}: {n} parties/people")
    return entries


if __name__ == "__main__":
    print("core (curated, spellings resolved from Wikipedia):")
    core = core_entries()
    print(f"  {len(core)} core entities")
    rows = core + build()
    # core first, so a curated entry wins the dedupe over a category one
    seen, merged = set(), []
    for r in rows:
        k = (r["en"], r["country"])
        if k in seen:
            continue
        seen.add(k)
        merged.append(r)
    rows = merged
    out = HERE / "people.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    print(f"\n{len(rows)} entries -> {out.name}")
    for r in rows[:10]:
        print(f"  {r['country']} {r['type']:6s} {r['ar'][0][:30]:32s} -> {r['en']}")
