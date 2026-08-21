#!/usr/bin/env python3
"""Build the LOCATION half of the gazetteer from GeoNames.

    python build_locations.py            # DZ MA TN IQ

Why GeoNames and not an LLM: the canonical romanisation of a place is a fact,
not something to generate. GeoNames is human-curated and CC-BY, and its
alternateNamesV2 table carries language-tagged names, so ولاية تلمسان -> Tlemcen
is a lookup, with zero hallucination risk by construction. See gazetteer README.

Output rows: {"ar": [surface forms], "en": canonical, "fr": ..., "type", "country"}.
The `ar` list is what a headline is matched against; `en` is the fix we inject.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / "cache"
# EH is Western Sahara: administered by Morocco, constant in this beat (Laayoune,
# Dakhla), and its own GeoNames country code. Its admin divisions are sparse in
# GeoNames, so the curated supplement (see build.py) fills the famous gaps.
COUNTRIES = ["DZ", "MA", "TN", "IQ", "EH"]

# Admin divisions (any population) plus real towns: administrative seats of every
# level, and other populated places above a floor. Villages are deliberately out
# - they never appear in a national headline and only add match cost.
ADMIN_CODES = {"ADM1", "ADM2"}
SEAT_CODES = {"PPLC", "PPLA", "PPLA2", "PPLA3"}
CITY_MIN_POP = 40_000

# English forms that name the UNIT rather than the place; stripped to recover the
# bare toponym, which is what appears in a headline.
UNIT_WORDS = (
    "Province", "Governorate", "Prefecture", "District", "Region",
    "Wilaya", "Wilayah", "Département", "Gouvernorat", "Provinces",
)


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "maghreb-digest-gazetteer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _dump(cc: str) -> Path:
    """Main geoname table for a country, cached."""
    out = CACHE / f"{cc}.txt"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(_fetch(f"https://download.geonames.org/export/dump/{cc}.zip")))
        out.write_bytes(z.read(f"{cc}.txt"))
    return out


def _alt(cc: str) -> Path:
    """Language-tagged alternate names, cached."""
    out = CACHE / f"alt_{cc}.txt"
    if not out.exists():
        z = zipfile.ZipFile(io.BytesIO(_fetch(f"https://download.geonames.org/export/dump/alternatenames/{cc}.zip")))
        out.write_bytes(z.read(f"{cc}.txt"))
    return out


def _alt_index(cc: str) -> dict[int, dict]:
    """geonameid -> {'ar': [...], 'en': [...], 'fr': [...]} with preferred first."""
    idx: dict[int, dict] = {}
    for line in _alt(cc).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 5:
            continue
        gid, lang, name, pref = p[1], p[2], p[3], p[4]
        if lang not in ("ar", "en", "fr"):
            continue
        try:
            gid = int(gid)
        except ValueError:
            continue
        rec = idx.setdefault(gid, {"ar": [], "en": [], "fr": []})
        (rec[lang].insert(0, name) if pref == "1" else rec[lang].append(name))
    return idx


def _canonical_en(en_forms: list[str], ascii_fallback: str) -> str:
    """The bare toponym: an English form carrying no unit word, shortest wins."""
    bare = [e for e in en_forms if not any(w in e for w in UNIT_WORDS)]
    if bare:
        return min(bare, key=len)
    # All forms are "X Province" etc.: strip the unit word off the shortest.
    if en_forms:
        e = min(en_forms, key=len)
        for w in UNIT_WORDS:
            e = e.replace(f" {w}", "").replace(f"{w} ", "").replace(f"{w} de ", "")
        return e.strip(" ,-")
    return ascii_fallback


def build(countries: list[str]) -> list[dict]:
    rows: list[dict] = []
    for cc in countries:
        alt = _alt_index(cc)
        n_here = 0
        for line in _dump(cc).read_text(encoding="utf-8").splitlines():
            c = line.split("\t")
            if len(c) < 15:
                continue
            gid, name, ascii_, fcode = int(c[0]), c[1], c[2], c[7]
            pop = int(c[14] or 0)
            is_admin = fcode in ADMIN_CODES
            is_city = fcode in SEAT_CODES or (fcode.startswith("PPL") and pop >= CITY_MIN_POP)
            if not (is_admin or is_city):
                continue
            a = alt.get(gid, {"ar": [], "en": [], "fr": []})
            ar = list(dict.fromkeys(a["ar"]))  # dedupe, keep order
            if not ar:
                continue  # cannot match a headline without an Arabic form
            en = _canonical_en(a["en"], ascii_)
            fr = a["fr"][0] if a["fr"] else en
            rows.append({
                "ar": ar,
                "en": en,
                "fr": fr,
                "type": "admin" if is_admin else "city",
                "country": cc,
            })
            n_here += 1
        print(f"  {cc}: {n_here} locations")
    return rows


if __name__ == "__main__":
    ccs = [a.upper() for a in sys.argv[1:]] or COUNTRIES
    rows = build(ccs)
    # Dedupe by (en, country) - an admin unit and its seat city share a name -
    # but UNION their Arabic surface forms so a form carried by only one of the
    # duplicates (e.g. العرائش on the city row, absent from the "Cercle de
    # Larache" admin row) is not lost. A city is preferred as the surviving row
    # since headlines mean the town.
    merged: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: (r["country"], r["type"] != "city", r["en"])):
        k = (r["en"], r["country"])
        if k in merged:
            for a in r["ar"]:
                if a not in merged[k]["ar"]:
                    merged[k]["ar"].append(a)
        else:
            merged[k] = r
    dedup = list(merged.values())
    out = HERE / "locations.json"
    out.write_text(json.dumps(dedup, ensure_ascii=False, indent=1) + "\n")
    print(f"\n{len(dedup)} unique locations -> {out.name}")
    for r in dedup[:8]:
        print(f"  {r['country']} {r['type']:5s} {'/'.join(r['ar'][:2]):28s} -> {r['en']}")
