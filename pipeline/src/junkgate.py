"""The junk gate: Jev, asked a bank of narrow questions, at stage 5.

Where it sits: after enrichment, before clustering. That is Tonio's choice and
it is the first point where an article has a title, a description and a
publisher section all at once.

What it is NOT: a replacement for triage. Triage runs on clusters and produces
the English headline the whole merge stage depends on; this runs on articles and
only ever removes them. Measured 2026-09-20, the two cost about the same - Qwen
triage ~$0.0045/day for 201 clusters in 7 batches of 30, Jev ~$0.0049/day for
219 articles at ~527 tokens each. Cost is not the argument for this and should
not be used as one.

The safety properties, all of them deliberate:

- Every question carries its own `status`. `report` records a would-be decision
  and removes nothing. Only a question that has earned it individually gets
  `exclude`. A question is never promoted because a sibling scored well - that
  is exactly how the old format screen came to delete 5 of 16 must-sees.
- Hard cases are two questions, not one adjective. `drop = ask AND NOT unless`,
  evaluated in Python. When a drop is wrong, the record says which half
  misfired.
- Absence of evidence keeps the article. A failed call, a missing probability,
  an empty title: all keep.
- Every decision is recorded with the probabilities that produced it, so a
  drop list can be judged by a human without re-running anything.
"""
from __future__ import annotations

import hashlib
import json
import re
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ENDPOINT = "https://ai-gateway.vercel.sh/v1/evaluate"
MODEL = os.getenv("DIGEST_JUNK_MODEL", "typesafe-ai/jev")
# DIRECT ROUTE. Since 29/09 Vercel's gateway admits about one Jev call per five
# minutes for this account (30/09 morning: 7 of 337 calls served; Vercel staff
# call it a "safeguard", community thread 49779, no end date). Tonio,
# 2026-09-30: pay TypeSafe directly instead. With TYPESAFE_API_KEY set, every
# Jev call goes to TypeSafe's own API; without it, the gateway as before. Same
# model, same price; the direct API names a yes/no question "noul" and returns
# the probability under that name.
#
# 2026-11-15: back to Vercel (Tonio: TypeSafe credit nearly gone, ~$14 left on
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
MAX_DESC = 320

_lock = threading.Lock()
_stats = {"calls": 0, "errors": 0, "throttles": 0, "tokens": 0, "seconds": 0.0,
          "remembered": 0}

# MEMORY ACROSS RUNS. The digest covers 48 h but runs daily, so about half of
# each run's articles were already judged the morning before (Iraq 27/09: 248
# of 543). A verdict depends only on the exact request - model, rendered state
# and question texts - so it is keyed on a hash of that request body: any edit
# to a question, a rescue, the context line or the article's text is a miss
# and gets asked afresh. Thresholds and `status` are applied after, in
# judge(), so changing those never needs a re-ask. Persisted by the workflow's
# pipeline/cache restore, like the label cache. Tonio, 2026-09-27.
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
        print(f"       junk gate: memory not written: {exc}")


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


def _direct_key() -> str | None:
    """The TypeSafe key, but only when DIGEST_JEV_ROUTE=typesafe."""
    return _env_key("TYPESAFE_API_KEY") if ROUTE == "typesafe" else None


def _key() -> str | None:
    """The key for whichever route _evaluate will take (see DIRECT ROUTE)."""
    return _direct_key() or _env_key("AI_GATEWAY_API_KEY")


def load_bank(country: str = "morocco", path: Path | None = None) -> dict:
    """The question bank rendered for one country.

    Country wording comes from `countries.<country>.values` (placeholders such
    as {DEMONYM} in the shared questions); a question's status is `exclude`
    only if the country lists it under `approved`, otherwise `report`. Raises
    if the country has no entry or a placeholder stays unfilled - a bank that
    silently kept Moroccan wording is exactly what this replaced.
    """
    path = path or Path(__file__).resolve().parent.parent / "config" / "junk_questions.yml"
    bank = yaml.safe_load(path.read_text())
    spec = (bank.pop("countries", None) or {}).get(country)
    if spec is None:
        raise KeyError(f"junk_questions.yml has no `countries.{country}` entry")
    values = {k: " ".join(str(v).split()) for k, v in (spec.get("values") or {}).items()}
    approved = set(spec.get("approved") or [])
    overrides = spec.get("overrides") or {}

    def render(text: str) -> str:
        for k, v in values.items():
            text = text.replace("{" + k + "}", v)
        # "a Algerian" -> "an Algerian"; Moroccan wording is unaffected.
        for v in values.values():
            if v[:1].lower() in "aeiou":
                text = re.sub(r"\b([Aa])(\s+)" + re.escape(v), r"\1n\2" + v, text)
        left = re.findall(r"\{[A-Z_]+\}", text)
        if left:
            raise KeyError(f"junk bank for {country}: unfilled {left}")
        return text

    bank["context"] = render(bank.get("context", ""))
    # Questions only one country asks (`countries.<c>.extra_questions`), so a
    # new question for Iraq neither changes Morocco's frozen bank nor adds a
    # report-only call to every other country's articles.
    bank["questions"] = list(bank["questions"]) + list(spec.get("extra_questions") or [])
    d = bank.get("defaults") or {}
    for q in bank["questions"]:
        q.update(overrides.get(q["id"], {}))
        for field in ("ask", "unless"):
            if q.get(field):
                q[field] = render(q[field])
        q.setdefault("threshold", d.get("threshold", 0.60))
        q.setdefault("rescue_threshold", d.get("rescue_threshold", 0.40))
        q.setdefault("state", d.get("state", "title"))
        q["status"] = "exclude" if q["id"] in approved else "report"
    unknown = approved - {q["id"] for q in bank["questions"]}
    if unknown:
        raise KeyError(f"junk bank for {country}: approved ids not in bank: {sorted(unknown)}")
    return bank


def _questions_payload(bank: dict, state_kind: str) -> dict:
    """Jev answers every question in one call against one state. Questions are
    grouped by which state they want, so an article costs at most two calls -
    one on the title alone, one on title-plus-description - rather than one per
    question."""
    out = {}
    for q in bank["questions"]:
        if q["state"] != state_kind:
            continue
        out[q["id"]] = {"type": "boolean", "instructions": q["ask"].strip()}
        if q.get("unless"):
            out[q["id"] + "__unless"] = {
                "type": "boolean",
                "instructions": q["unless"].strip(),
            }
    return out


def _evaluate(state: str, questions: dict, key: str, tries: int = 3) -> dict | None:
    body = json.dumps({"model": MODEL, "state": state, "questions": questions}).encode()
    # Memory is keyed on the gateway-shaped request on either route, so
    # switching routes does not forget yesterday's verdicts.
    mkey = hashlib.sha256(body).hexdigest()
    endpoint = ENDPOINT
    direct = _direct_key()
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
            _stats["remembered"] += 1
            return dict(_memory[mkey])
    with _lock:
        if breaker["open"]:
            breaker["skipped"] += 1
            _stats["errors"] += 1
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
                    _stats["calls"] += 1
                    usage = data.get("usage", {})
                    _stats["tokens"] += usage.get("inputTokens") or usage.get("input_tokens") or 0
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
                        _stats["throttles"] += 1
                    time.sleep(delay)
                    delay = min(delay * 2, 8)
                else:
                    time.sleep(2)
            except Exception:
                if attempt == tries - 1:
                    break
                time.sleep(2)
        with _lock:
            _stats["errors"] += 1
            breaker["recent"] = (breaker["recent"] + [False])[-BREAKER_WINDOW:]
            if breaker["recent"].count(False) >= BREAKER_AFTER and not breaker["open"]:
                breaker["open"] = True
                print(f"       jev: {BREAKER_AFTER} of the last {len(breaker['recent'])} calls "
                      "failed - Jev treated as DOWN for the rest of this run (nothing "
                      "filtered or merged by it)", flush=True)
        return None
    finally:
        with _lock:
            _stats["seconds"] += time.time() - started


def _state_for(item: dict, kind: str, context: str = "") -> str:
    title = (item.get("title") or "").strip()
    if not title:
        return ""
    head = f"{context}\n" if context else ""
    if kind == "title":
        return head + title
    desc = (item.get("summary") or item.get("body") or "").strip()[:MAX_DESC]
    # A description that merely repeats the headline adds nothing and costs
    # tokens; several of these outlets emit exactly that.
    if desc and desc[:60].lower() == title[:60].lower():
        desc = ""
    section = (item.get("section") or "").strip()
    parts = [title]
    if desc:
        parts.append(desc)
    if section:
        parts.append(f"(publisher section: {section})")
    return head + "\n".join(parts)


def judge(item: dict, bank: dict, key: str) -> dict:
    """Every question's verdict for one article. Never raises."""
    probs: dict = {}
    states: dict = {}
    for kind in ("title", "title+description"):
        questions = _questions_payload(bank, kind)
        if not questions:
            continue
        state = _state_for(item, kind, bank.get("context", ""))
        if not state.strip():
            continue
        states[kind] = state          # the exact input, so a verdict can be replayed
        got = _evaluate(state, questions, key)
        if got:
            probs.update(got)

    fired, would_drop, dropped = [], [], []
    for q in bank["questions"]:
        p = probs.get(q["id"])
        if p is None:
            continue                      # no evidence: never a reason to drop
        if p < q["threshold"]:
            continue
        rescue = probs.get(q["id"] + "__unless")
        if q.get("unless"):
            if rescue is None or rescue >= q["rescue_threshold"]:
                continue                  # rescued, or nothing to rescue with
        fired.append(q["id"])
        (dropped if q["status"] == "exclude" else would_drop).append(q["id"])
    return {
        "probs": probs,
        "states": states,
        "fired": fired,          # matched, whatever the status
        "would_drop": would_drop,  # matched, but the question is report-only
        "drop": dropped,         # matched, and the question is allowed to act
    }


def bank_id(bank: dict) -> str:
    """Identity of a rendered bank + model, stamped on gate traces so a replay
    knows exactly which questions, thresholds and statuses produced them."""
    import hashlib  # noqa: PLC0415
    blob = json.dumps({"model": MODEL, "bank": bank}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def stats() -> str:
    s = _stats
    if not s["calls"] and not s["errors"] and not s["remembered"]:
        return "junk gate: not used"
    n = s["calls"] + s["errors"]
    return (
        f"junk gate: {s['calls']}/{n} calls ok, {s['errors']} failed, "
        f"{s['throttles']} throttles, {s['tokens']} tokens "
        f"(${s['tokens'] / 1e6 * 0.042:.4f}), {s['seconds'] / max(n, 1):.1f}s avg, "
        f"{s['remembered']} answered from memory, "
        f"via {'TypeSafe direct' if _direct_key() else 'Vercel gateway'}"
    )
