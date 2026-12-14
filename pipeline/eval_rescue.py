#!/usr/bin/env python3
"""Before/after for changed junk rescues, replayed on a build's gate trace.

    python pipeline/eval_rescue.py gate-trace-tunisia.json labels.json

Only the RESCUE (`unless`) side is re-asked, and only on articles the trace
shows a question fired on: a rescue can only save articles, so articles that
no question flagged cannot change. The ask probabilities come from the trace.

States: the exact rendered state when the trace carries it (`states`, since
385c8d8); otherwise rebuilt from the saved title + 200-char summary, which is
APPROXIMATE for title+description questions and reported as such.

labels.json: [{"title": ..., "label": "keep"|"drop"|"unsure"}] - a human
verdict on whether the article should survive the junk gate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import jev  # noqa: E402
import junkgate  # noqa: E402


def decide(bank: dict, probs: dict) -> list[str]:
    out = []
    for q in bank["questions"]:
        p = probs.get(q["id"])
        if p is None or p < q["threshold"]:
            continue
        if q.get("unless"):
            r = probs.get(q["id"] + "__unless")
            if r is None or r >= q["rescue_threshold"]:
                continue
        if q["status"] == "exclude":
            out.append(q["id"])
    return out


def main() -> None:
    trace = json.loads(Path(sys.argv[1]).read_text())
    labels = {x["title"]: x["label"] for x in json.loads(Path(sys.argv[2]).read_text())}
    country = trace["country"]
    bank = junkgate.load_bank(country)
    key = jev.api_key()
    exact = approx = 0
    rows = [r for r in trace["junk"] if r.get("fired")]
    table = []
    for r in rows:
        states = r.get("states") or {}
        probs = dict(r["probs"])
        for q in bank["questions"]:
            if q["id"] not in r["fired"] or not q.get("unless"):
                continue
            state = states.get(q["state"])
            if state:
                exact += 1
            else:
                approx += 1
                state = junkgate.state_for(r, q["state"], bank["context"])
            got = jev.evaluate(state, {"u": {"type": "boolean",
                                                   "instructions": q["unless"].strip()}}, key)
            if got and got.get("u") is not None:
                probs[q["id"] + "__unless"] = got["u"]
        before = decide(bank, r["probs"])   # old rescues, all questions approved
        after = decide(bank, probs)
        table.append((labels.get(r["title"], "?"), bool(before), bool(after), after, r))

    def count(lab, dropped_idx):
        return sum(1 for t in table if t[0] == lab and t[dropped_idx])

    print(f"{country}: {len(rows)} flagged articles; rescue states exact {exact}, approximate {approx}")
    print(f"{'':28s}{'old rescues':>14s}{'new rescues':>14s}")
    for lab, name in (("keep", "should KEEP but removed"), ("drop", "junk, removed (good)"),
                      ("unsure", "unsure, removed")):
        print(f"  {name:26s}{count(lab, 1):>10d}/{sum(1 for t in table if t[0] == lab):<3d}"
              f"{count(lab, 2):>10d}/{sum(1 for t in table if t[0] == lab):<3d}")
    print("\nstill removed although KEEP:")
    for lab, b, a, qs, r in table:
        if lab == "keep" and a:
            print(f"   [{','.join(qs)}] {r['title'][:100]}")
    print("\nnewly SAVED although junk:")
    for lab, b, a, qs, r in table:
        if lab == "drop" and b and not a:
            print(f"   {r['title'][:100]}")
    print(f"\n{jev.summary()}")


if __name__ == "__main__":
    main()
