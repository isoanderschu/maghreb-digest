"""Translation gate: one newsroom's straight translations removed before Jev.

Iraq's Shafaq, 964 and Rudaw each publish an English and an Arabic edition.
Labelled on the 27/09 candidate build (bridge thread iraq-enar-duplicates),
64 of 121 English articles were straight translations of the same newsroom's
Arabic article - same event, same facts, nothing material added. Tonio,
2026-09-27: "Those need to go", before the junk gate spends on both copies.

Two stages, because embeddings alone cannot tell a translation from a second
article on the same event (sim >= 0.65 mutual: 42 right, 4 real articles
lost; >= 0.75: 10 right, 0 lost):

1. Shortlist. Within one configured newsroom, embed each article's title plus
   the start of its description (bge-m3, multilingual). An English article
   and an Arabic one are a candidate when each is the other's nearest
   neighbour, they score >= SHORTLIST_SIM, and they appeared within
   MAX_HOURS of each other.
2. Verdict. One Jev yes/no per candidate: are these the same report in two
   languages? Measured: at >= 0.6, 41 of 42 removals right (the one error a
   later dollar-rate update), 41 of the 64 translations caught. Jev errs
   conservative: a missed translation is still merged downstream.

What happens to a confirmed pair (run.py) - revised the same day, after the
first version DELETED the Arabic copy here and a candidate build showed the
cost of that (Codex had warned): clustering runs within one language, so the
Arabic copy was often the only bridge between the English article and the
other Arabic outlets on the event. 10 of 36 removals left the English story
with fewer outlets, and the Nasiriyah land probe then appeared twice. So now:

- the Arabic copy is NOT junk-gated (the saving Tonio asked for): it inherits
  the English copy's verdict, removed if and only if that one is;
- it stays in the stream as a bridge, and the pair is a forced merge edge, so
  the two copies always end in one story;
- at publish it is folded into the English article's `translations` link, so
  the reader sees one article, the Arabic one link away.

No evidence keeps both as ordinary articles: a failed call, a missing
probability, a failed embedding.

A pair check costs ~460 tokens of Jev against ~1,870 for junk-gating the
article it removes. Verdicts share the junk gate's memory (keyed on the exact
request), so a pair judged yesterday is free today.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np

import jevmerge
import junkgate

SHORTLIST_SIM = 0.50
MAX_HOURS = 24
VERDICT = 0.6
MAX_DESC = 300

QUESTION = {
    "same": {
        "type": "boolean",
        "instructions": (
            "Are A and B the same news report published in two languages - the "
            "same event, the same facts and figures, the same people quoted - so "
            "that a reader of one learns nothing material from the other? Answer "
            "no if one reports a different update, angle, figure or event, or "
            "covers only part of the other."
        ),
    }
}
LANG_NAME = {"en": "English", "ar": "Arabic", "fr": "French"}


def _text(it: dict) -> str:
    desc = (it.get("summary") or it.get("body") or "")[:MAX_DESC]
    return f"{it.get('title') or ''}. {desc}".strip()


def _close_in_time(a: dict, b: dict) -> bool:
    pa, pb = a.get("published_at"), b.get("published_at")
    if not pa or not pb:
        return True                    # undated: the verdict still has to agree
    return abs(pa - pb) <= timedelta(hours=MAX_HOURS)


def link(items: list[dict], spec: dict, key: str | None) -> list[dict]:
    """Mark confirmed translation pairs in place and return the trace rows.
    The copy in `drop` gets `translation_of` = the kept copy's url_hash; the
    kept copy gets `translations`. `spec` is the country's `translation_gate`:
    {newsrooms: [...], keep: "en", drop: "ar"}."""
    trace: list[dict] = []
    if not key or not spec:
        return trace
    keep_lang, drop_lang = spec.get("keep", "en"), spec.get("drop", "ar")
    for room in spec.get("newsrooms", []):
        keep = [it for it in items if it.get("newsroom") == room and it.get("lang") == keep_lang]
        other = [it for it in items if it.get("newsroom") == room and it.get("lang") == drop_lang]
        if not keep or not other:
            continue
        ve = jevmerge._embed([_text(it) for it in keep])
        vo = jevmerge._embed([_text(it) for it in other])
        if ve is None or vo is None:
            print(f"       translation gate: {room}: embedding failed, kept both editions")
            continue
        ve = ve / np.linalg.norm(ve, axis=1, keepdims=True)
        vo = vo / np.linalg.norm(vo, axis=1, keepdims=True)
        sim = ve @ vo.T
        # Candidates first, then the verdicts through the same worker pool as
        # the junk gate: one pair at a time made this stage the slowest place
        # to be when Jev is throttled (30/09: 20 minutes, build timed out).
        cands = []
        for i, en in enumerate(keep):
            j = int(sim[i].argmax())
            s = float(sim[i, j])
            if s < SHORTLIST_SIM or int(sim[:, j].argmax()) != i:
                continue
            ar = other[j]
            if not _close_in_time(en, ar):
                continue
            state = (
                "Two articles from the same news outlet.\n"
                f"A ({LANG_NAME.get(keep_lang, keep_lang)}): {_text(en)}\n"
                f"B ({LANG_NAME.get(drop_lang, drop_lang)}): {_text(ar)}"
            )
            cands.append((en, ar, s, state))
        with ThreadPoolExecutor(junkgate.WORKERS) as pool:
            answers = list(pool.map(
                lambda c: junkgate._evaluate(c[3], QUESTION, key), cands))
        for (en, ar, s, state), got in zip(cands, answers):
            p = (got or {}).get("same")
            drop = p is not None and p >= VERDICT
            trace.append({
                "newsroom": room, "sim": round(s, 3), "p": p, "drop": drop,
                "kept": {"url": en.get("url"), "title": en.get("title")},
                "other": {"url": ar.get("url"), "title": ar.get("title"),
                          "published_at": ar["published_at"].isoformat()
                          if ar.get("published_at") else None},
                "state": state,
            })
            if drop:
                ar["translation_of"] = en["url_hash"]
                en.setdefault("translations", []).append({
                    "url": ar.get("url"), "title": ar.get("title"),
                    "lang": ar.get("lang"), "published_at": ar.get("published_at"),
                })
    return trace
    keep_lang, drop_lang = spec.get("keep", "en"), spec.get("drop", "ar")
    for room in spec.get("newsrooms", []):
        keep = [it for it in items if it.get("newsroom") == room and it.get("lang") == keep_lang]
        other = [it for it in items if it.get("newsroom") == room and it.get("lang") == drop_lang]
        if not keep or not other:
            continue
        ve = jevmerge._embed([_text(it) for it in keep])
        vo = jevmerge._embed([_text(it) for it in other])
        if ve is None or vo is None:
            print(f"       translation gate: {room}: embedding failed, kept both editions")
            continue
        ve = ve / np.linalg.norm(ve, axis=1, keepdims=True)
        vo = vo / np.linalg.norm(vo, axis=1, keepdims=True)
        sim = ve @ vo.T
        for i, en in enumerate(keep):
            j = int(sim[i].argmax())
            s = float(sim[i, j])
            if s < SHORTLIST_SIM or int(sim[:, j].argmax()) != i:
                continue
            ar = other[j]
            if not _close_in_time(en, ar):
                continue
            state = (
                "Two articles from the same news outlet.\n"
                f"A ({LANG_NAME.get(keep_lang, keep_lang)}): {_text(en)}\n"
                f"B ({LANG_NAME.get(drop_lang, drop_lang)}): {_text(ar)}"
            )
            got = junkgate._evaluate(state, QUESTION, key)
            p = (got or {}).get("same")
            drop = p is not None and p >= VERDICT
            trace.append({
                "newsroom": room, "sim": round(s, 3), "p": p, "drop": drop,
                "kept": {"url": en.get("url"), "title": en.get("title")},
                "other": {"url": ar.get("url"), "title": ar.get("title"),
                          "published_at": ar["published_at"].isoformat()
                          if ar.get("published_at") else None},
                "state": state,
            })
            if drop:
                ar["translation_of"] = en["url_hash"]
                en.setdefault("translations", []).append({
                    "url": ar.get("url"), "title": ar.get("title"),
                    "lang": ar.get("lang"), "published_at": ar.get("published_at"),
                })
    return trace
