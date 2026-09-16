"""Replay production triage on the stories of a frozen snapshot.

    python pipeline/eval_triage.py pipeline/fixtures/morocco-2026-09-15.json \
        --gold pipeline/fixtures/morocco-2026-09-15.gold.json --out replay.json
    python pipeline/eval_triage.py <snapshot> --gold <gold> --levels replay.json

Calls label.triage_clusters - the function run.py calls - with the country's
current config and NO cache, on each published story's articles (lead article
first). Triage reads titles and languages only, which a snapshot keeps, so a
changed prompt or schema can be judged on a known day.

Not an exact replay of that day's run: production triages before cross-language
merging and re-triages merged stories afterwards. It is a frozen-story
classification comparison, which is what a shortlist change needs.

--out saves every judgement (the model's own level, the enforced level, the
facts and evidence, why central was blocked) with the fixture hash and the
prompt/model provenance, so a result can be diagnosed later. --levels rescores
such a file without calling the model.

gold.json maps story positions (A<n>, as in all-stories.md) to "central", "not"
or "unsure"; "_same_event" lists positions that are one event, counted once for
event recall. Unsure stories and stories the model failed to return are left
out of the scores and reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import run  # noqa: E402 - for the .env loader, so local keys match a real run
import llm  # noqa: E402
import label  # noqa: E402


def replay(digest: dict, stories: list[dict]) -> dict:
    run._load_dotenv()
    if not llm.available():
        sys.exit(f"no provider with a key in chain {llm.chain()} - set DIGEST_LLM "
                 "(CI uses deepinfra,anthropic with DIGEST_LLM_MODEL=Qwen/Qwen3-32B)")
    print(f"llm: {llm.describe()}")
    cfg = yaml.safe_load((ROOT / "config" / f"{digest['country']}.yml").read_text())
    clusters = [
        sorted(s["articles"], key=lambda a: str(a.get("is_lead")).lower() != "true")
        for s in stories
    ]
    t0 = time.monotonic()
    rows = label.triage_clusters(clusters, cache_path=None,
                                 country=digest["country"], cfg=cfg)
    print(f"triaged {sum(1 for r in rows if r)} of {len(stories)} in "
          f"{time.monotonic() - t0:.0f}s")
    return {
        "provenance": label.provenance(digest["country"], cfg),
        "rows": {f"A{i}": r for i, r in enumerate(rows)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--levels", type=Path,
                    help="rescore a previous --out file instead of calling the model")
    args = ap.parse_args()

    raw = args.snapshot.read_bytes()
    digest = json.loads(raw)
    stories = digest["stories"]
    fixture_sha = hashlib.sha256(raw).hexdigest()

    if args.levels:
        result = json.loads(args.levels.read_text())
        if "rows" not in result:  # an older levels-only file
            result = {"rows": {k: {"beat_relevance": v} if v else None
                               for k, v in result.items()}}
    else:
        result = replay(digest, stories)
        result["fixture_sha256"] = fixture_sha
        if args.out:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))

    rows = [result["rows"].get(f"A{i}") for i in range(len(stories))]
    level = [(r or {}).get("beat_relevance") for r in rows]
    model = [(r or {}).get("model_level", (r or {}).get("beat_relevance")) for r in rows]

    print(f"fixture {fixture_sha[:12]} | provenance {result.get('provenance')}")
    before = Counter(s.get("beat_relevance") for s in stories)
    after, raw_after = Counter(level), Counter(model)
    print(f"  {'level':<9} {'published':>9} {'model':>6} {'enforced':>8}")
    for lvl in ("central", "relevant", "marginal", "off_beat", None):
        print(f"  {str(lvl):<9} {before.get(lvl, 0):>9} {raw_after.get(lvl, 0):>6} "
              f"{after.get(lvl, 0):>8}")
    blocked = Counter((r or {}).get("central_blocked") for r in rows
                      if (r or {}).get("central_blocked"))
    if blocked:
        print("  central blocked by code: " +
              ", ".join(f"{n} {why}" for why, n in blocked.most_common()))

    if not args.gold:
        return
    gold = json.loads(args.gold.read_text())
    failed = [i for i, r in enumerate(rows) if r is None]
    judged = {int(k[1:]): v for k, v in gold.items()
              if k.startswith("A") and v in ("central", "not")}
    tp = [i for i, v in judged.items() if v == "central" and level[i] == "central" and rows[i]]
    fn = [i for i, v in judged.items() if v == "central" and level[i] != "central" and rows[i]]
    fp = [i for i, v in judged.items() if v == "not" and level[i] == "central" and rows[i]]

    events: list[set[int]] = [{int(a[1:]) for a in g} for g in gold.get("_same_event", [])]
    grouped = set().union(*events) if events else set()
    events += [{i} for i, v in judged.items() if v == "central" and i not in grouped]
    events = [e for e in events if any(judged.get(i) == "central" for i in e)]
    kept_events = [e for e in events if any(i in tp for i in e)]

    print(f"\nvs gold: records {len(tp)}/{len(tp) + len(fn)} | events "
          f"{len(kept_events)}/{len(events)} | wrongly central {len(fp)} | "
          f"precision {len(tp) / max(1, len(tp) + len(fp)):.0%} | "
          f"model failed to return {len(failed)}")

    def show(i: int) -> str:
        r = rows[i] or {}
        facts = (f"model={r.get('model_level')} kind={r.get('kind')} "
                 f"cons={r.get('consequence')} act={r.get('action_happened')}")
        why = f" blocked: {r['central_blocked']}" if r.get("central_blocked") else ""
        return f"    A{i:<4} {stories[i]['headline_en'][:70]}\n           {facts}{why}"

    if fn:
        print("  MISSED (gold central, not central here):")
        for i in fn:
            print(show(i))
    if fp:
        print("  WRONGLY CENTRAL:")
        for i in fp:
            print(show(i))
    if failed:
        print("  FAILED: " + ", ".join(f"A{i}" for i in failed))


if __name__ == "__main__":
    main()
