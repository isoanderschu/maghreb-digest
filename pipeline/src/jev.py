"""Client for Jev (typesafe-ai/jev), the yes/no question model every gate uses.

The junk gate, the translation gate, the merge step and X attachment all ask
Jev the same way: one state, a set of boolean questions, a probability per
question. This module owns what they share - the route and key, the request
with its retries, the circuit breaker, the memory of past answers across runs,
and the call counters - so there is one lock, one breaker and one set of
numbers per run whichever gate asked.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://ai-gateway.vercel.sh/v1/evaluate"
MODEL = os.getenv("DIGEST_JUNK_MODEL", "typesafe-ai/jev")
# DIRECT ROUTE. Since 29/09 Vercel's gateway admits about one Jev call per five
# minutes for this account (30/09 morning: 7 of 337 calls served; Vercel staff
# call it a "safeguard", community thread 49779, no end date). The fix was
# to pay TypeSafe directly instead. With TYPESAFE_API_KEY set, every
# Jev call goes to TypeSafe's own API; without it, the gateway as before. Same
# model, same price; the direct API names a yes/no question "noul" and returns
# the probability under that name.
#
# 2026-11-15: back to Vercel (TypeSafe credit nearly gone, credit left on
# Vercel, and the gateway serves Jev again). The route is now chosen by
# DIGEST_JEV_ROUTE: "vercel" (default) or "typesafe". The workflow reads it
# from the repo variable of the same name, so switching back needs no code.
ROUTE = os.getenv("DIGEST_JEV_ROUTE", "").strip().lower() or "vercel"
DIRECT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DIRECT_MODEL = os.getenv("DIGEST_JEV_DIRECT_MODEL", "jev-latest")
# Measured 2026-09-20, before and after buying gateway credits. On the FREE
# tier a 478-call run took 1109s with 355 throttles (4.6s/call); on the paid
# tier the same volume runs in ~24s at 8 workers with zero 429s (0.05s/call
# effective). The free tier rate-limits per model; the paid tier does not.
# 12 workers produced a 504 from the provider, so 8 is the tested ceiling.
WORKERS = int(os.getenv("DIGEST_JUNK_WORKERS", "8"))
# Gateway list price, USD per million input tokens.
PRICE_PER_MTOK = 0.042

_lock = threading.Lock()
counters = {"calls": 0, "errors": 0, "throttles": 0, "tokens": 0, "seconds": 0.0,
          "remembered": 0}

# MEMORY ACROSS RUNS. The digest covers 48 h but runs daily, so about half of
# each run's articles were already judged the morning before (Iraq 27/09: 248
# of 543). A verdict depends only on the exact request - model, rendered state
# and question texts - so it is keyed on a hash of that request body: any edit
# to a question, a rescue, the context line or the article's text is a miss
# and gets asked afresh. Thresholds and `status` are applied after, in
# junkgate.judge(), so changing those never needs a re-ask. Persisted by the workflow's
# pipeline/cache restore, like the label cache.
# CIRCUIT BREAKER. When Jev refuses outright (29/09: Vercel answered every call
# with 429 "No access to this model at this time"), each call used to retry
# for ~60 s; ~600 articles per country at 4 workers would outlast the job's
# 30-minute ceiling and the country would publish NOTHING. After
# BREAKER_AFTER calls in a row fail completely, every later call returns
# "no answer" at once - which the gate already treats as "keep" and the
# merge as "don't merge" - so the digest ships on time, unfiltered.
#
# 30/09: "8 in a row" was not enough. Vercel's throttle lets an occasional
# call through, which reset the count, and each failed call still retried for
# ~60 s: Iraq's translation gate (one pair at a time) sat in those retries for
# 20 minutes and the build hit its time limit - Iraq published nothing. So the
# breaker now opens when BREAKER_AFTER of the last BREAKER_WINDOW calls
# failed, and a failing call gives up after ~6 s (3 tries), not ~60 s.
BREAKER_AFTER = int(os.getenv("DIGEST_JEV_BREAKER", "8"))
BREAKER_WINDOW = 12
breaker = {"recent": [], "open": False, "skipped": 0}

_memory: dict[str, dict] = {}
_used: set[str] = set()
_memory_path: list[Path] = []


def load_memory(path: Path) -> None:
    """Idempotent per path: the translation gate (transgate.py) loads it first
    and the junk gate's second load must not forget what the first used."""
    if _memory_path and _memory_path[0] == path:
        return
    _memory_path[:] = [path]
    _memory.clear()
    _used.clear()
    try:
        _memory.update(json.loads(path.read_text()))
    except (OSError, ValueError):
        pass                      # a cold memory costs money, not correctness


def save_memory(path: Path) -> None:
    """Keep only what this run used: anything older has left the window."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: _memory[k] for k in _used if k in _memory}))
    except OSError as exc:  # noqa: BLE001
        print(f"       jev: memory not written: {exc}")


_env_keys: dict[str, str | None] = {}


def _env_key(name: str) -> str | None:
    if name not in _env_keys:
        key = os.getenv(name)
        env = Path(__file__).resolve().parent.parent.parent / ".env"
        if not key and env.exists():
            for line in env.read_text().splitlines():
                if line.startswith(name + "="):
                    key = line.split("=", 1)[1].strip()
        _env_keys[name] = key or None
    return _env_keys[name]


def direct_api_key() -> str | None:
    """The TypeSafe key, but only when DIGEST_JEV_ROUTE=typesafe."""
    return _env_key("TYPESAFE_API_KEY") if ROUTE == "typesafe" else None


def api_key() -> str | None:
    """The key for whichever route evaluate() will take (see DIRECT ROUTE)."""
    return direct_api_key() or _env_key("AI_GATEWAY_API_KEY")


def evaluate(state: str, questions: dict, key: str, tries: int = 3) -> dict | None:
    body = json.dumps({"model": MODEL, "state": state, "questions": questions}).encode()
    # Memory is keyed on the gateway-shaped request on either route, so
    # switching routes does not forget yesterday's verdicts.
    mkey = hashlib.sha256(body).hexdigest()
    endpoint = ENDPOINT
    direct = direct_api_key()
    if direct:
        endpoint, key = DIRECT_ENDPOINT, direct
        body = json.dumps({
            "model": DIRECT_MODEL, "state": state,
            "questions": {k: {**q, "type": "noul"} if q.get("type") == "boolean" else q
                          for k, q in questions.items()},
        }).encode()
    with _lock:
        _used.add(mkey)
        if mkey in _memory:
            counters["remembered"] += 1
            return dict(_memory[mkey])
    with _lock:
        if breaker["open"]:
            breaker["skipped"] += 1
            counters["errors"] += 1
            return None
    delay = 2.0
    started = time.time()
    try:
        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    endpoint, data=body,
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.loads(r.read())
                with _lock:
                    counters["calls"] += 1
                    usage = data.get("usage", {})
                    counters["tokens"] += usage.get("inputTokens") or usage.get("input_tokens") or 0
                got = {k: v.get("probability", v.get("noul"))
                       for k, v in data["answers"].items()}
                with _lock:
                    _memory[mkey] = got
                    breaker["recent"] = (breaker["recent"] + [True])[-BREAKER_WINDOW:]
                return got
            except urllib.error.HTTPError as exc:
                if attempt == tries - 1:
                    break
                if exc.code == 429:
                    with _lock:
                        counters["throttles"] += 1
                    time.sleep(delay)
                    delay = min(delay * 2, 8)
                else:
                    time.sleep(2)
            except Exception:
                if attempt == tries - 1:
                    break
                time.sleep(2)
        with _lock:
            counters["errors"] += 1
            breaker["recent"] = (breaker["recent"] + [False])[-BREAKER_WINDOW:]
            if breaker["recent"].count(False) >= BREAKER_AFTER and not breaker["open"]:
                breaker["open"] = True
                print(f"       jev: {BREAKER_AFTER} of the last {len(breaker['recent'])} calls "
                      "failed - Jev treated as DOWN for the rest of this run (nothing "
                      "filtered or merged by it)", flush=True)
        return None
    finally:
        with _lock:
            counters["seconds"] += time.time() - started


def cost_usd(tokens: int) -> float:
    return round(tokens / 1e6 * PRICE_PER_MTOK, 5)


def usage_since(before: dict) -> dict:
    """Calls, failures, tokens and cost since `before`, a copy of `counters`."""
    tokens = counters["tokens"] - before["tokens"]
    return {"calls": counters["calls"] - before["calls"],
            "failed": counters["errors"] - before["errors"],
            "tokens": tokens, "cost_usd": cost_usd(tokens)}


def summary(label: str = "junk gate") -> str:
    s = counters
    if not s["calls"] and not s["errors"] and not s["remembered"]:
        return f"{label}: not used"
    n = s["calls"] + s["errors"]
    return (
        f"{label}: {s['calls']}/{n} calls ok, {s['errors']} failed, "
        f"{s['throttles']} throttles, {s['tokens']} tokens "
        f"(${s['tokens'] / 1e6 * PRICE_PER_MTOK:.4f}), {s['seconds'] / max(n, 1):.1f}s avg, "
        f"{s['remembered']} answered from memory, "
        f"via {'TypeSafe direct' if direct_api_key() else 'Vercel gateway'}"
    )
