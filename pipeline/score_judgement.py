"""Score pages against a blind judgement made with judge_packet.py.

    python pipeline/score_judgement.py <key.json> --must 4,11,30 \
        --page single=<eval_overview --out.json> --page borda=<...json>

`--must` lists the packet row numbers the judge marked must-see. Reports, per
page: how many must-sees are on the 14-story page, which are missing, and why
each missing one was lost - screened out, never central (triage), or ranked
below the page. Also lists every must-see the screen dropped, which is a screen
failure regardless of page.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key", type=Path)
    ap.add_argument("--must", required=True)
    ap.add_argument("--junk", default="",
                    help="packet rows the judge marked junk: counted on each page and in the screen")
    ap.add_argument("--reviewed", action="store_true",
                    help="the judge confirmed they went through the whole packet, so unmarked "
                         "rows count as acceptable rather than unjudged")
    ap.add_argument("--page", action="append", default=[],
                    help="name=path to an eval_overview.py --out report")
    args = ap.parse_args()

    key = json.loads(args.key.read_text())
    must = [n.strip() for n in args.must.split(",") if n.strip()]
    must_ids = {key[n]["id"]: n for n in must}
    junk = [n.strip() for n in args.junk.split(",") if n.strip()]
    junk_ids = {key[n]["id"]: n for n in junk}

    # Screen removals are read from each page's own report below - the packet
    # bucket records the screen's format label, not whether a code guard (the
    # digit rule, report mode) let the story through.
    tail = [n for n in must if key[n]["bucket"].startswith(("tail", "unlabelled"))]
    print(f"{len(must)} must-see rows | {len(junk)} junk rows | outside central "
          f"(triage miss): {tail or 'none'}")
    print("unmarked rows count as: " + ("acceptable (judge confirmed the packet is done)"
                                        if args.reviewed else "UNJUDGED - junk counts are a "
                                        "lower bound until the judge confirms"))

    for spec in args.page:
        name, _, path = spec.partition("=")
        rep = json.loads(Path(path).read_text())
        page = [e["lead_id"] for e in rep["order"]]
        cands = {c["id"] for c in rep["candidates"]}
        dropped = {r["id"] for r in rep.get("screened_out", [])}
        hits = [must_ids[i] for i in page if i in must_ids]
        missing = []
        for sid, row in must_ids.items():
            if sid in page:
                continue
            why = ("screened out" if sid in dropped else "ranked below page" if sid in cands
                   else "not central")
            missing.append(f"#{row} ({why})")
        print(f"\n{name}: {len(hits)}/{len(must)} must-sees on the page "
              f"(max possible {min(len(must), len(page))}) | config {rep.get('rank_config')}")
        print(f"   missing: {', '.join(missing) or 'none'}")
        wrongly = [f"#{must_ids[i]}" for i in must_ids if i in dropped]
        print(f"   must-sees the screen removed: {len(wrongly)} {wrongly or ''}")
        if junk_ids:
            on_page = [f"#{junk_ids[i]}" for i in page if i in junk_ids]
            caught = [f"#{junk_ids[i]}" for i in junk_ids if i in dropped]
            central_junk = [i for i in junk_ids if i in cands or i in dropped]
            print(f"   junk slots: {len(on_page)}/{len(page)} {on_page or ''} | junk the "
                  f"screen removed: {len(caught)} of {len(central_junk)} junk in central")


if __name__ == "__main__":
    main()
