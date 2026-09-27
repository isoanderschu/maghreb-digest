"""One JSON-in / JSON-out call, against whichever provider is configured.

Every LLM call in the pipeline is the same shape: a fixed system prompt, a JSON
payload of things to judge, and a schema the answer must satisfy. That is the
only interface this module exposes, which is what makes swapping providers a
config change rather than a rewrite.

Why this exists: on a measured day the three countries need ~160,000 tokens
across ~40 calls. On Haiku 4.5 that is ~$5.50/month; on an open model it is
between $0 and $0.75. The work - translating headlines and filling a fixed enum
- does not need a frontier model, but it DOES need Arabic, which is where the
model choice actually matters. See compare_models.py.

Configuration, all environment:

    DIGEST_LLM=cerebras                 provider chain, comma-separated,
                                        tried in order until one answers
    DIGEST_LLM_MODEL=qwen-3-32b         override the provider's default model
    CEREBRAS_API_KEY / DEEPINFRA_API_KEY / ANTHROPIC_API_KEY

Default is `anthropic` so an unconfigured checkout behaves exactly as before.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

import requests

# ---- Providers.
#
# All figures below are from each provider's OWN rate-limit docs, checked
# 2026-08-19. An earlier version of this file used third-party blog numbers for
# Cerebras and got two of them wrong (context 8,192 rather than 65,536; TPM
# 60,000 rather than 30,000), so: verify against the vendor, not a summary.
#
# `context` is the input+output ceiling. `tpm`/`rpm` are the FREE-tier limits -
# pacing to those is safe on a paid tier too, just slower than necessary.
#
# For Cerebras free, RPM is the binding constraint, not TPM: at ~4,600 tokens a
# call, 30,000 TPM would allow ~6.5 calls/minute but RPM caps it at 5.
PROVIDERS: dict[str, dict] = {
    "anthropic": {
        "kind": "anthropic",
        "key_env": "ANTHROPIC_API_KEY",
        "model": "claude-haiku-4-5",
        "context": 200_000,
        "tpm": None,
        "rpm": None,
    },
    "cerebras": {
        "kind": "openai",
        "key_env": "CEREBRAS_API_KEY",
        "base_url": "https://api.cerebras.ai/v1",
        # Verified live 2026-08-19: /v1/models returns ONLY gpt-oss-120b and
        # gemma-4-31b. The Qwen3 and Llama entries in Cerebras's public docs are
        # not on this account, so do not configure them here without re-checking
        # `GET /v1/models` first - an unavailable id fails the whole chain hop.
        "model": "gemma-4-31b",
        "context": 65_536,   # free tier; 131,072 on Developer
        "tpm": 30_000,
        "rpm": 5,
    },
    "deepinfra": {
        "kind": "openai",
        "key_env": "DEEPINFRA_API_KEY",
        "base_url": "https://api.deepinfra.com/v1/openai",
        "model": "Qwen/Qwen3-32B",
        "context": 131_072,
        "tpm": None,
        "rpm": None,
    },
}

DEFAULT_CHAIN = "anthropic"
TIMEOUT = 180  # DeepInfra cold starts have exceeded 120s


# Which provider:model actually answered each tag, last time it was called. The
# chain falls through silently, so a run that asked for Haiku and was served by
# the next provider looks identical in the output - and an evaluation of "Haiku
# vs Qwen" would then compare Qwen with Qwen.
LAST_ANSWER: dict[str, str] = {}

# What each run actually spends, from the token counts the providers return.
# Until 2026-09-27 the Qwen and Haiku lines of the cost overview were estimates
# from prompt sizes; this makes them a number. List prices, $ per million
# tokens (input, output) - update when a provider reprices.
PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "Qwen/Qwen3-32B": (0.08, 0.28),
    "Qwen/Qwen3-235B-A22B-Instruct-2507": (0.09, 0.55),
}
_usage_lock = threading.Lock()
USAGE: dict[str, list[int]] = {}      # model -> [calls, input tokens, output tokens]


def _record(model: str, tokens_in: int, tokens_out: int) -> None:
    with _usage_lock:
        row = USAGE.setdefault(model, [0, 0, 0])
        row[0] += 1
        row[1] += int(tokens_in or 0)
        row[2] += int(tokens_out or 0)


def usage_report() -> str:
    """One line per model: calls, tokens and dollars at list price."""
    lines, total = [], 0.0
    for model, (calls, tin, tout) in sorted(USAGE.items()):
        pin, pout = PRICES.get(model, (0.0, 0.0))
        usd = tin / 1e6 * pin + tout / 1e6 * pout
        total += usd
        price = f"${usd:.4f}" if model in PRICES else "no price on file"
        lines.append(f"       llm: {model}: {calls} calls, {tin} in / {tout} out, {price}")
    lines.append(f"       llm: total ${total:.4f}")
    return "\n".join(lines)


def chain() -> list[str]:
    """Providers to try, in order. Unknown names are dropped with a warning."""
    # `or DEFAULT_CHAIN`, not getenv's default argument. An unset GitHub Actions
    # *variable* interpolates to an EMPTY STRING rather than being absent, so
    # `getenv("DIGEST_LLM", "anthropic")` returned "" and the chain resolved to
    # nothing. That shipped a digest with no English headlines, no summaries and
    # no cross-language merging - silently, because every pass degrades politely.
    names = [
        n.strip()
        for n in (os.getenv("DIGEST_LLM") or DEFAULT_CHAIN).split(",")
        if n.strip()
    ]
    out = []
    for name in names:
        if name in PROVIDERS:
            out.append(name)
        else:
            print(f"    llm: unknown provider {name!r}, skipping")
    return out


def model_for(name: str) -> str:
    """The model id, with the env override applying only to the first provider.

    A chain of `cerebras,deepinfra` runs different model ids for the same model
    family (`qwen-3-32b` vs `Qwen/Qwen3-32B`), so a single override cannot be
    right for both.
    """
    override = os.getenv("DIGEST_LLM_MODEL")
    if override and chain() and name == chain()[0]:
        return override
    return PROVIDERS[name]["model"]


def available() -> bool:
    """True when at least one configured provider has a key."""
    return any(os.getenv(PROVIDERS[n]["key_env"]) for n in chain())


def describe(keys: bool = True) -> str:
    """The resolved provider chain.

    `keys=False` omits the "(NO KEY)" markers, giving a string that depends only
    on configuration and not on which machine is running. That matters because
    describe() feeds the label-cache key and the published provenance block: with
    the markers included, identical code produced a different prompt hash locally
    (no ANTHROPIC_API_KEY) than in CI (key present), which made a snapshot's
    provenance impossible to compare against a checkout and led to a real
    misdiagnosis - a digest was read as "built with an older prompt" when it had
    in fact been built with the current one.
    """
    parts = []
    for name in chain():
        ok = "" if (not keys or os.getenv(PROVIDERS[name]["key_env"])) else " (NO KEY)"
        parts.append(f"{name}:{model_for(name)}{ok}")
    return " -> ".join(parts) or "none configured"


_ARABIC = re.compile(r"[؀-ۿ]")


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: ~4 chars/token Latin, ~2.5 for Arabic script.

    Only used for pacing and the context guard, never for billing, so being
    approximate is fine - but it must not UNDER-count Arabic, or the context
    guard would wave through a request that the provider then rejects.
    """
    arabic = len(_ARABIC.findall(text))
    return int(arabic / 2.5 + (len(text) - arabic) / 4) + 1


class _Pacer:
    """Token-bucket rate limiter, one per provider.

    The pipeline fires its ~40 calls back to back with no pacing of its own, so
    against a free tier it would burn the whole minute's allowance in seconds
    and then take 429s for the rest of the run. Sleeping to stay under the
    published TPM turns that into a steady trickle instead.
    """

    def __init__(self, tpm: int | None, rpm: int | None) -> None:
        self.tpm, self.rpm = tpm, rpm
        self.tokens = float(tpm or 0)
        self.requests = float(rpm or 0)
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def take(self, tokens: int) -> None:
        if not self.tpm and not self.rpm:
            return
        with self.lock:
            while True:
                now = time.monotonic()
                elapsed = now - self.updated
                self.updated = now
                if self.tpm:
                    self.tokens = min(self.tpm, self.tokens + elapsed * self.tpm / 60.0)
                if self.rpm:
                    self.requests = min(
                        self.rpm, self.requests + elapsed * self.rpm / 60.0
                    )
                # A single call larger than the whole per-minute budget can never
                # be afforded; let it through and take the 429 rather than spin.
                token_ok = not self.tpm or self.tokens >= tokens or tokens > self.tpm
                request_ok = not self.rpm or self.requests >= 1
                if token_ok and request_ok:
                    if self.tpm:
                        self.tokens -= tokens
                    if self.rpm:
                        self.requests -= 1
                    return
                waits = []
                if self.tpm and not token_ok:
                    waits.append((tokens - self.tokens) * 60.0 / self.tpm)
                if self.rpm and not request_ok:
                    waits.append((1 - self.requests) * 60.0 / self.rpm)
                wait = max(waits)
                print(f"    llm: pacing, waiting {wait:.1f}s for rate limit")
                time.sleep(min(wait, 30.0))


_pacers: dict[str, _Pacer] = {}


def _pacer(name: str) -> _Pacer:
    if name not in _pacers:
        _pacers[name] = _Pacer(PROVIDERS[name].get("tpm"), PROVIDERS[name].get("rpm"))
    return _pacers[name]


def _anthropic_call(
    name: str, system: str, payload: list, schema: dict, max_tokens: int,
    model: str | None = None,
) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model or model_for(name),
        max_tokens=max_tokens,
        system=system,
        output_config={"format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        _record(model or model_for(name), usage.input_tokens, usage.output_tokens)
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def _openai_call(
    name: str, system: str, payload: list, schema: dict, max_tokens: int,
    model: str | None = None,
) -> dict:
    """OpenAI-compatible chat completion with schema-enforced JSON.

    Structured-output support varies by provider AND by model, so a rejected
    `json_schema` falls back to plain JSON mode plus our own parse. The schema
    is still sent in the system prompt in that case, which is what makes the
    fallback usually produce the right shape anyway.
    """
    spec = PROVIDERS[name]
    body = {
        "model": model or model_for(name),
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "result", "strict": True, "schema": schema},
        },
        # Turn OFF chain-of-thought. This is not a preference, it is what makes
        # hybrid-reasoning models usable here at all: thinking tokens are drawn
        # from max_tokens, so on a 30-story batch the model reasons until the
        # budget is gone and returns EMPTY content. Measured: Qwen3-32B answered
        # a 6-story batch fine and returned nothing on every 30-story batch, and
        # gpt-oss-120b failed 67% of batches the same way.
        #
        # Both spellings are sent because providers disagree on which they
        # honour. They are also both OPTIONAL - see the strip-and-retry below.
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Authorization": f"Bearer {os.environ[spec['key_env']]}",
        "Content-Type": "application/json",
    }
    url = f"{spec['base_url']}/chat/completions"

    r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)

    # A 400 here is usually the provider refusing one optional key, not the
    # request being wrong. Two of them are negotiated away rather than lost:
    #
    #   json_schema           - fall back to plain JSON mode, schema in prompt.
    #   the reasoning switches - an earlier version of this file assumed "an
    #     unrecognised extra key is ignored rather than rejected". Cerebras
    #     disproved that on 2026-08-20 by answering HTTP 400 "property
    #     'chat_template_kwargs' is unsupported" to EVERY batch, labelling
    #     0/230 - a silent-shaped failure, since the chain just falls through.
    #
    # Dropping a reasoning switch can make a hybrid model return empty content;
    # that raises its own named error below, which is still far better than
    # failing every call outright.
    for _ in range(3):
        if r.status_code != 400:
            break
        blob = (r.text or "").lower()
        if "json_schema" in blob and body["response_format"]["type"] == "json_schema":
            body["response_format"] = {"type": "json_object"}
            body["messages"][0]["content"] = (
                f"{system}\n\nRespond with JSON matching this schema exactly:\n"
                f"{json.dumps(schema, ensure_ascii=False)}"
            )
        else:
            drop = next(
                (k for k in ("chat_template_kwargs", "reasoning_effort")
                 if k in body and k.lower() in blob),
                None,
            )
            if drop is None:
                break
            print(f"    llm: {name} rejects {drop!r}; retrying without it")
            del body[drop]
        r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
    r.raise_for_status()

    data = r.json()
    usage = data.get("usage") or {}
    _record(body["model"], usage.get("prompt_tokens"), usage.get("completion_tokens"))
    message = data["choices"][0].get("message") or {}
    text = message.get("content") or ""
    # Belt and braces: if a model reasons anyway, drop the block rather than
    # feeding it to the JSON parser.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        # Say WHY it is empty. A bare JSONDecodeError on an empty string sent me
        # looking at the schema when the real cause was the token budget.
        spent = len(message.get("reasoning") or "")
        raise ValueError(
            "empty content"
            + (f"; model spent {spent} chars on reasoning" if spent else "")
            + f" (max_tokens={max_tokens} - raise it, or disable reasoning)"
        )
    # Some open models wrap JSON in a ```json fence despite JSON mode.
    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.S)
    return json.loads(fence.group(1) if fence else text)


def complete_json(
    system: str,
    payload: list,
    schema: dict,
    max_tokens: int,
    tag: str = "llm",
    attempts: int = 3,
    prefer: list[str] | None = None,
    model: str | None = None,
) -> dict | None:
    """One schema-enforced call. None on total failure - callers degrade.

    `prefer` puts specific providers at the front of the chain for THIS call, and
    `model` overrides the model id on whichever provider answers. Both exist for
    the overview ranking pass: it is one small call per country per day that
    decides the whole front page, so it is worth a stronger model than the bulk
    triage that labels 300 stories - and the fallback chain still protects it.

    Walks the provider chain: a provider without a key, out of quota, or erroring
    hands off to the next. That is what makes a free tier safe to depend on -
    when Cerebras's daily allowance runs out the run continues on DeepInfra
    rather than publishing a digest with no English headlines.
    """
    names = [n for n in chain() if os.getenv(PROVIDERS[n]["key_env"])]
    if prefer:
        head = [n for n in prefer if n in PROVIDERS and os.getenv(PROVIDERS[n]["key_env"])]
        names = head + [n for n in names if n not in head]
    if not names:
        # Loud, because every caller degrades politely on None: a local run
        # with DIGEST_LLM unset resolved to a keyless Anthropic-only chain and
        # produced a whole overview from fallbacks without one error line.
        print(f"    {tag}: no provider with a key in chain {chain()}; skipped")
        return None

    prompt_tokens = estimate_tokens(system) + estimate_tokens(
        json.dumps(payload, ensure_ascii=False)
    )

    for name in names:
        spec = PROVIDERS[name]
        budget = spec["context"] - max_tokens
        if prompt_tokens > budget:
            # Skipping is right, not truncating: a dropped story keeps its
            # original-language headline, a truncated batch loses items silently.
            print(
                f"    {tag}: {prompt_tokens} tokens exceeds {name}'s "
                f"{spec['context']} context (minus {max_tokens} output); trying next"
            )
            continue

        for i in range(attempts):
            try:
                _pacer(name).take(prompt_tokens + max_tokens)
                use = model if (model and prefer and name in prefer) else None
                call = _anthropic_call if spec["kind"] == "anthropic" else _openai_call
                result = call(name, system, payload, schema, max_tokens, model=use)
                LAST_ANSWER[tag] = f"{name}:{use or model_for(name)}"
                if prefer:
                    # A preferred call that quietly lands on a fallback provider
                    # looks identical in the output, so say who answered.
                    print(f"    {tag}: answered by {name}:{use or model_for(name)}")
                return result
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else 0
                if code == 429 and i < attempts - 1:
                    time.sleep(2**i * 5)
                    continue
                if code == 402:
                    print(
                        f"    {tag}: {name} HTTP 402 - no credit on this account "
                        "(check the provider's billing tab); falling through"
                    )
                else:
                    body = exc.response.text[:120] if exc.response is not None else ""
                    print(f"    {tag}: {name} HTTP {code}; {body}")
                break
            except Exception as exc:  # noqa: BLE001 - fall through to next provider
                print(f"    {tag}: {name} {type(exc).__name__}: {str(exc)[:120]}")
                if i == attempts - 1:
                    break
                time.sleep(2**i)
    return None
