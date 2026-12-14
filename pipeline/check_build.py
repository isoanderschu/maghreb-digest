#!/usr/bin/env python3
"""Offline end-to-end check of run.build(): same input, same page.

    python3 pipeline/check_build.py            # compare every case
    python3 pipeline/check_build.py --update   # record the current output

Each case in fixtures/build/<case>.case.json runs the real pipeline in its own
process with every network and paid call replaced:

- fetch_source returns the case's articles, passed through the real
  fetch._decorate, so they carry the same fields a live fetch gives them;
- enrichment copies the summary into the body, as --no-enrich does;
- the LLM (llm.complete_json) answers from the case file, keyed on the payload;
- Jev and the embedding API are reached through the real clients, with
  urllib.request.urlopen answered by a deterministic fake (see _jev, _embed);
- X posts go through the real x_fetch._normalise;
- any other network access raises.

The clock is frozen at the case's `now`, ROOT and web/data point at a temporary
directory (so caches start cold and nothing in the repo is written), and
time.sleep is a no-op, so retries cost nothing.

What is compared: the published snapshot, the Jev health line run.py writes
for the alert job, and how many calls of each kind were made. Any difference
fails the check; --update records the current output as the expectation.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import zlib
from datetime import datetime as _real_datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "fixtures" / "build"

# Tags the fakes read. Article titles carry <junk-question-id> to make Jev
# flag them (<id:rescue> to rescue), English headlines and post glosses carry
# [E<n>] for the event they report, and the two editions of one newsroom's
# translated article share a [T<n>] tag.
_TAG = re.compile(r"\[[ET]\d+\]")


# ---- the fakes -------------------------------------------------------------

def _tags(text: str) -> set[str]:
    return set(_TAG.findall(text or ""))


def _vector(text: str, dim: int = 256) -> list[float]:
    """Hashed bag of words; event and translation tags weigh most, so texts
    about the same tagged event are each other's nearest neighbours."""
    v = [0.0] * dim
    for tok in re.findall(r"\[[et]\d+\]|\w+", (text or "").lower()):
        v[zlib.crc32(tok.encode()) % dim] += 8.0 if tok.startswith("[") else 1.0
    if not any(v):
        v[0] = 1.0
    return v


def _line(state: str, prefix: str) -> str:
    return next((ln for ln in state.splitlines() if ln.startswith(prefix)), "")


def _jev_answer(state: str, questions: dict) -> dict:
    """One probability per question, from the tags in the state."""
    out = {}
    for qid in questions:
        if re.fullmatch(r"c\d+", qid):           # merge: Candidate n vs MAIN
            a, b = _line(state, "MAIN:"), _line(state, f"Candidate {qid[1:]}:")
            p = 0.95 if _tags(a) & _tags(b) else 0.10
        elif re.fullmatch(r"s\d+", qid):         # X attach: Story n vs POST
            a, b = _line(state, "POST by"), _line(state, f"Story {qid[1:]}:")
            p = 0.92 if _tags(a) & _tags(b) else 0.08
        elif qid == "same":                      # translation gate: A vs B
            a, b = _line(state, "A ("), _line(state, "B (")
            p = 0.90 if _tags(a) & _tags(b) else 0.10
        elif qid.endswith("__unless"):           # junk rescue
            p = 0.90 if f"<{qid[:-8]}:rescue>" in state else 0.05
        else:                                    # junk question
            p = 0.90 if f"<{qid}>" in state or f"<{qid}:rescue>" in state else 0.05
        out[qid] = {"probability": p}
    return out


class _Response:
    def __init__(self, data: dict):
        self._body = json.dumps(data).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _install(case: dict, calls: dict) -> None:
    """Replace every outside call. Imports happen here, after the env is set."""
    import socket
    import time
    import urllib.error
    import urllib.request

    import run
    import enrich
    import fetch
    import embed
    import jev
    import llm
    import research
    import x_fetch

    lock = threading.Lock()

    def count(kind: str) -> None:
        # Fetch and Jev run in worker threads.
        with lock:
            calls[kind] = calls.get(kind, 0) + 1

    def no_network(*_a, **_k):
        raise RuntimeError("check_build: unexpected network access")

    socket.socket.connect = no_network
    time.sleep = lambda _s: None

    fail_embed = case.get("fail_embed_when_input_contains")

    def urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        body = json.loads(req.data)
        if url == embed.URL:
            count("embed")
            texts = body["input"]
            if fail_embed and any(fail_embed in t for t in texts):
                count("embed_failed")
                raise urllib.error.HTTPError(url, 503, "down", {}, None)
            return _Response({"data": [{"index": i, "embedding": _vector(t)}
                                       for i, t in enumerate(texts)]})
        if url in (jev.ENDPOINT, jev.DIRECT_ENDPOINT):
            count("jev")
            return _Response({"answers": _jev_answer(body["state"], body["questions"]),
                              "usage": {"inputTokens": 100}})
        raise RuntimeError(f"check_build: unexpected request to {url}")

    urllib.request.urlopen = urlopen

    by_source = case["articles"]
    now = _real_datetime.fromisoformat(case["now"])

    def fake_fetch(source: dict, window: int) -> list[dict]:
        count("fetch")
        rows = []
        for a in by_source.get(source["id"], []):
            rows.append({
                "url": a["url"], "title": a["title"], "summary": a.get("summary", ""),
                "published_at": now - timedelta(hours=a["hours_ago"]),
                "image_url": a.get("image_url"),
                **({"section": a["section"]} if a.get("section") else {}),
            })
        return fetch._decorate(source, rows, window)

    def fake_enrich(items, **_kw):
        for it in items:
            it.setdefault("body", it.get("summary", ""))
        return items

    run.fetch_source = fake_fetch
    enrich.enrich_all = fake_enrich
    research.collect = lambda *_a, **_k: []

    accounts_posts = case.get("posts", [])

    def fake_accounts(accounts, window_hours, key=None, cache_path=None):
        count("x_fetch")
        known = {a["handle"].lower(): a for a in accounts}
        out = []
        for raw in accounts_posts:
            acct = known.get(raw["handle"].lower())
            if acct:
                row = dict(raw, createdAt=(now - timedelta(hours=raw["hours_ago"])
                                           ).strftime("%a %b %d %H:%M:%S +0000 %Y"))
                post = x_fetch._normalise(row, acct)
                if post:
                    out.append(post)
        return out

    x_fetch.fetch_accounts = fake_accounts

    english = case["english"]
    glosses = case.get("post_triage", {})

    def triage_row(row: dict) -> dict:
        titles = [t["title"] for t in row["titles"]]
        known = [english[t] for t in titles if t in english]
        first = known[0] if known else {"en": f"EN: {titles[0]}"}
        head = first["en"] + (" (all outlets)" if len(titles) > 2 else "")
        return {"id": row["id"], "headline_en": head, "country_in_event": True,
                "beat_relevance": first.get("level", "relevant"),
                "iptc_topic": first.get("topic", "politics")}

    def complete_json(system, payload, schema, max_tokens, tag="llm", **_kw):
        kind = tag.split(" batch")[0]
        count("llm:" + kind)
        if kind == "triage":
            return {"stories": [triage_row(r) for r in payload]}
        if kind == "summaries":
            return {"stories": [{"id": r["id"],
                                 "summary_en": "Summary of " + r["articles"][0]["title"]}
                                for r in payload]}
        if kind == "x-triage":
            rows = []
            for r in payload:
                g = next((v for k, v in glosses.items() if k in r["text"]), None)
                if g:
                    rows.append({"id": r["id"], "gloss_en": g["gloss"],
                                 "beat_relevance": g["level"]})
            return {"posts": rows}
        if kind == "screen":
            return {"stories": []}
        if kind == "rank":
            order = sorted(payload, key=lambda p: (-p["outlets"], p["id"]))
            return {"order": [{"id": p["id"], "why": ""} for p in order]}
        raise RuntimeError(f"check_build: unexpected LLM call {tag!r}")

    llm.complete_json = complete_json


def _freeze(now: _real_datetime) -> None:
    """datetime.now() returns `now` in every pipeline module."""

    class _Meta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _real_datetime)

    class Frozen(_real_datetime, metaclass=_Meta):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    for mod in list(sys.modules.values()):
        path = getattr(mod, "__file__", "") or ""
        if path.startswith(str(HERE)) and getattr(mod, "datetime", None) is _real_datetime:
            mod.datetime = Frozen


# ---- one case, in this process ---------------------------------------------

def run_case(name: str) -> dict:
    case = json.loads((CASES / f"{name}.case.json").read_text())
    for k in [k for k in os.environ if k.startswith("DIGEST_") or k.endswith("_API_KEY")]:
        del os.environ[k]
    os.environ.update({
        "DIGEST_LLM": "deepinfra,anthropic",
        "DIGEST_LLM_MODEL": "Qwen/Qwen3-32B",
        "DEEPINFRA_API_KEY": "test",
        "ANTHROPIC_API_KEY": "test",
        "AI_GATEWAY_API_KEY": "test",
    })
    tmp = Path(tempfile.mkdtemp(prefix="check-build-"))
    (tmp / "root").mkdir()
    (tmp / "root" / "config").symlink_to(HERE / "config")
    web = tmp / "web"
    web.mkdir()
    if case.get("previous"):
        (web / f"{case['country']}.json").write_text(json.dumps(case["previous"]))

    sys.path.insert(0, str(HERE / "src"))
    sys.path.insert(0, str(HERE))
    import run

    calls: dict[str, int] = {}
    _install(case, calls)
    run.ROOT, run.WEB_DATA = tmp / "root", web
    _freeze(_real_datetime.fromisoformat(case["now"]))

    digest = run.build(case["country"], case.get("window", 36), True, "medium",
                       case.get("label_budget", 16), 150.0, do_x=True)
    import jev
    health = {k: jev.counters[k] for k in ("calls", "errors", "remembered")}
    health["breaker_open"] = jev.breaker["open"]
    return {"snapshot": digest, "jev_health": health, "calls": dict(sorted(calls.items()))}


# ---- driver ----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--case", help=argparse.SUPPRESS)   # internal: one case, JSON to stdout
    args = ap.parse_args()

    if args.case:
        out = run_case(args.case)
        sys.stdout.write("\n@@RESULT@@\n" + json.dumps(out, ensure_ascii=False, indent=1,
                                                       sort_keys=True, default=str))
        return 0

    failed = 0
    cases = sorted(CASES.glob("*.case.json"))
    if not cases:
        print(f"FAIL: no cases in {CASES}")
        return 1
    for path in cases:
        name = path.name.removesuffix(".case.json")
        proc = subprocess.run([sys.executable, "-B", __file__, "--case", name],
                              capture_output=True, text=True)
        if proc.returncode or "@@RESULT@@" not in proc.stdout:
            print(f"FAIL {name}: the build crashed\n{proc.stdout[-3000:]}{proc.stderr[-3000:]}")
            failed += 1
            continue
        got = proc.stdout.split("@@RESULT@@\n", 1)[1]
        want_path = CASES / f"{name}.expected.json"
        if args.update:
            want_path.write_text(got + "\n")
            print(f"recorded {name}")
            continue
        if not want_path.exists():
            print(f"FAIL {name}: no {want_path.name}; record it with --update")
            failed += 1
            continue
        want = want_path.read_text().rstrip("\n")
        if got == want:
            print(f"ok   {name}")
        else:
            failed += 1
            diff = difflib.unified_diff(want.splitlines(), got.splitlines(),
                                        "expected", "got", lineterm="", n=2)
            print(f"FAIL {name}: output changed\n" + "\n".join(list(diff)[:80]))
    print("all builds match" if not failed else f"{failed} case(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
