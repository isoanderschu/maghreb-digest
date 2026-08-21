#!/usr/bin/env python3
"""Assemble the gazetteer: GeoNames locations + curated government terms.

    python build.py           # rebuilds locations.json first, then merges

Output pipeline/gazetteer/gazetteer.json is the file the pipeline loads. Rerun
when GeoNames or gov_terms.yml changes; it is committed, the GeoNames cache is
not.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

import build_locations

HERE = Path(__file__).parent
COUNTRY_OF = {"DZ": "algeria", "MA": "morocco", "TN": "tunisia", "IQ": "iraq", "EH": "morocco"}


def main() -> None:
    locations = build_locations.build(build_locations.COUNTRIES)
    # dedupe+union exactly as build_locations does on write
    merged: dict[tuple, dict] = {}
    for r in sorted(locations, key=lambda r: (r["country"], r["type"] != "city", r["en"])):
        k = (r["en"], r["country"])
        if k in merged:
            for a in r["ar"]:
                if a not in merged[k]["ar"]:
                    merged[k]["ar"].append(a)
        else:
            merged[k] = dict(r)
    entries = list(merged.values())

    gov = yaml.safe_load((HERE / "gov_terms.yml").read_text())
    for scope, items in gov.items():
        for it in items:
            entries.append({
                "ar": it["ar"],
                "en": it["en"],
                "fr": it.get("fr", it["en"]),
                "type": "gov",
                "country": None if scope == "shared" else scope,
            })

    out = HERE / "gazetteer.json"
    out.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n")
    kinds: dict[str, int] = {}
    for e in entries:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print(f"\ngazetteer.json: {len(entries)} entries {kinds}")


if __name__ == "__main__":
    main()
