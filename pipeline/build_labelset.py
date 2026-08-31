#!/usr/bin/env python3
"""Sample stories from published snapshots into a set a human can label.

    python pipeline/build_labelset.py [--n 200]

Writes web/data/labelset.json, which the /label page walks through.

WHY SAMPLED, NOT RANDOM. 11,000 distinct stories sit in git history, and a
uniform sample of them would be mostly quiet chaff that the model and a human
would both wave through - lots of labels, almost no information. What is worth a
human's time is the DISAGREEMENT ZONE: the places the model's judgement is
actually load-bearing and could be wrong in either direction.

  - everything it called `central` (over-promotion is the loudest complaint)
  - `marginal` and `relevant` stories several outlets carried (under-promotion:
    corroborated stories the ranking is holding back)
  - a smaller slice of the quiet tail, as a control - if a human waves all of
    those through too, the sample was not actually adversarial

Each row carries the model's own verdict so agreement can be scored, but the
/label page never SHOWS it: seeing the machine's answer first is the fastest way
to get a rubber-stamped set that measures nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
WEB_DATA = ROOT.parent / "web" / "data"
COUNTRIES = ("morocco", "algeria", "tunisia")


# ---- Mirror of web/lib/data.ts rankedStories(). Kept in step by hand; if the
# weights there change, change them here, because the whole point of the
# `ranked` mode is to label what the reader ACTUALLY sees.
BEAT_RANK = {"central": 3, "relevant": 2, "marginal": 1, "off_beat": 0}
TOPIC_WEIGHT = {
    "politics": 1.0, "conflict, war and peace": 0.9,
    "economy, business and finance": 0.9, "labour": 0.85,
    "crime, law and justice": 0.7, "education": 0.7, "society": 0.65,
    "religion": 0.6, "environment": 0.55, "health": 0.5,
    "disaster, accident and emergency incident": 0.5,
    "science and technology": 0.45,
    "arts, culture, entertainment and media": 0.45,
    "human interest": 0.3, "lifestyle and leisure": 0.25,
    "weather": 0.2, "sport": 0.2,
}
_STOP = set(
    "the a an of in on at and or to for from with by is are was were after over "
    "up down new says say said calls call amid its his her their".split()
)


def _terms(story: dict) -> set[str]:
    import re as _re
    text = (story.get("headline_en") or "").lower()
    return {
        w for w in _re.sub(r"[^a-z0-9\s]", " ", text).split()
        if len(w) > 3 and w not in _STOP
    }


def ranked_top(digest: dict, limit: int = 14) -> list[dict]:
    """What the site would put on the page for this country-day."""
    import math

    pool = [s for s in digest.get("stories", []) if not s.get("excluded")]
    eligible = [
        s for s in pool
        if BEAT_RANK.get(s.get("beat_relevance"), 1) >= 2 or not s.get("beat_relevance")
    ]
    if len(eligible) < limit:
        eligible = pool
    def relevance(s: dict) -> float:
        return (
            0.40 * (BEAT_RANK.get(s.get("beat_relevance"), 1) / 3)
            + 0.25 * TOPIC_WEIGHT.get(s.get("topic") or "", 0.55)
            + 0.20 * (math.log2(1 + _outlets(s)) / math.log2(5))
            + 0.15 * (s.get("salience") or 0)
        )
    scored = sorted(
        ({"s": s, "r": relevance(s), "t": _terms(s)} for s in eligible),
        key=lambda x: -x["r"],
    )
    picked: list[dict] = []
    rest = list(scored)
    while len(picked) < limit and rest:
        best_i, best_v = 0, -1e9
        for i, cand in enumerate(rest):
            red = max(
                (
                    len(cand["t"] & p["t"]) / min(len(cand["t"]), len(p["t"]))
                    if cand["t"] and p["t"] else 0.0
                )
                for p in picked
            ) if picked else 0.0
            v = 0.72 * cand["r"] - 0.28 * red
            if v > best_v:
                best_v, best_i = v, i
        picked.append(rest.pop(best_i))
    return [p["s"] for p in picked]


def _today() -> str:
    import datetime
    return datetime.date.today().isoformat()


def _snapshots() -> list[tuple[str, dict]]:
    shas = subprocess.run(
        ["git", "log", "--format=%H", "--", "web/data"],
        capture_output=True, text=True, cwd=ROOT.parent,
    ).stdout.split()
    out = []
    for sha in shas:
        for country in COUNTRIES:
            r = subprocess.run(
                ["git", "show", f"{sha}:web/data/{country}.json"],
                capture_output=True, text=True, cwd=ROOT.parent,
            )
            if r.returncode:
                continue
            try:
                out.append((country, json.loads(r.stdout)))
            except json.JSONDecodeError:
                continue
    return out


def _outlets(story: dict) -> int:
    return len({a.get("newsroom") or a.get("source_name") for a in story["articles"]})


def _stable_id(country: str, story: dict) -> str:
    """Identity from CONTENT, not from the daily index.

    The published `id` is `<cc>-<date>-<NNN>`, a per-run counter, so the same
    string is reused every day for whatever story happens to land in that slot.
    Keying labels on it silently applied one judgement to three unrelated
    Tunisian stories (tu-20260822-047 was rain-season risk points, road-accident
    statistics AND a seizure of inedible food), and the scorer's dict then
    discarded two of the three.

    A hash of the country plus the article URLs is stable across runs and
    distinct per story, which is what a label key has to be.
    """
    urls = sorted((a.get("url") or "") for a in story.get("articles", []))
    material = country + "|" + "|".join(urls)
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _split_of(stable_id: str) -> str:
    """dev / val / test, decided by the id itself.

    Assigned at BUILD time rather than at scoring time. A shuffle computed while
    scoring depends on which labels happened to be submitted, so scoring after
    150 labels and again after 200 could move a story between teaching and
    testing - which quietly invalidates both. Hashing the id fixes a story's
    role for the life of the set.

      dev  (~30%) choose few-shot anchors here, and only here
      val  (~35%) iterate against this while developing
      test (~35%) a lockbox: read once, when choosing the final version
    """
    bucket = int(hashlib.sha256(f"split:{stable_id}".encode()).hexdigest(), 16) % 100
    if bucket < 30:
        return "dev"
    return "val" if bucket < 65 else "test"


def collect() -> list[dict]:
    seen: set[tuple] = set()
    seen_urls: list[frozenset] = []
    rows: list[dict] = []
    for country, digest in _snapshots():
        for s in digest.get("stories", []):
            head = (s.get("headline_en") or "").strip()
            if not head:
                continue
            urls = frozenset(a.get("url") or "" for a in s["articles"])
            key = (country, head.lower())
            # Also drop a story that shares any article URL with one already
            # taken: the same event across two snapshots is one item to judge,
            # and letting both through could put one copy in dev and the other
            # in test, which leaks the answer.
            if key in seen or any(urls & u for u in seen_urls):
                continue
            seen.add(key)
            seen_urls.append(urls)
            sid = _stable_id(country, s)
            rows.append({
                "id": sid,
                "split": _split_of(sid),
                "country": country,
                "date": (digest.get("digest_date") or "")[:10],
                "headline": head,
                "summary": s.get("summary_en") or "",
                "topic": s.get("topic"),
                "outlets": _outlets(s),
                "sources": [
                    {"name": a.get("source_name"), "title": (a.get("title") or "")[:150]}
                    for a in s["articles"][:4]
                ],
                # EXACTLY what production triage receives: the first two titles
                # with their real languages. Scoring previously rebuilt this as a
                # single title tagged "fr", so Arabic stories were triaged as
                # French and never got their gazetteer hints - a score could then
                # move because the INPUT changed, not the prompt.
                "titles": [
                    {"lang": a.get("lang"), "title": a.get("title")}
                    for a in s["articles"][:2]
                ],
                # The model's own call. Kept for scoring, never shown while labelling.
                "model_beat": s.get("beat_relevance"),
            })
    return rows


def collect_ranked(days: int = 5) -> list[dict]:
    """The stories the reader ACTUALLY saw, newest country-days first.

    The adversarial sample answers "is the classifier calibrated". This answers
    the question the reader is really asking - "is my page any good" - because it
    labels complete country-days of the ranked output, which is what makes
    precision@14 computable at all. It also puts the labeller in front of what
    the system BELIEVES is relevant, rather than a mix in which most rows are
    obviously fine and teach nothing.
    """
    seen: set[str] = set()
    seen_urls: list[frozenset] = []
    rows: list[dict] = []
    per_country: dict[str, int] = {}
    for country, digest in _snapshots():          # newest first
        if per_country.get(country, 0) >= days:
            continue
        top = ranked_top(digest)
        if not top:
            continue
        per_country[country] = per_country.get(country, 0) + 1
        for pos, s in enumerate(top, 1):
            head = (s.get("headline_en") or "").strip()
            if not head:
                continue
            urls = frozenset(a.get("url") or "" for a in s["articles"])
            sid = _stable_id(country, s)
            if sid in seen or any(urls & u for u in seen_urls):
                continue
            seen.add(sid)
            seen_urls.append(urls)
            rows.append({
                "id": sid,
                "split": _split_of(sid),
                "country": country,
                "date": (digest.get("digest_date") or "")[:10],
                "rank": pos,
                "headline": head,
                "summary": s.get("summary_en") or "",
                "topic": s.get("topic"),
                "outlets": _outlets(s),
                "sources": [
                    {"name": a.get("source_name"), "title": (a.get("title") or "")[:150]}
                    for a in s["articles"][:4]
                ],
                "titles": [
                    {"lang": a.get("lang"), "title": a.get("title")}
                    for a in s["articles"][:2]
                ],
                "model_beat": s.get("beat_relevance"),
            })
    return rows


def sample(rows: list[dict], n: int, seed: int = 20260831) -> list[dict]:
    rng = random.Random(seed)
    central = [r for r in rows if r["model_beat"] == "central"]
    corroborated = [
        r for r in rows
        if r["model_beat"] in ("relevant", "marginal") and r["outlets"] >= 2
    ]
    tail = [
        r for r in rows
        if r["model_beat"] in ("marginal", "off_beat") and r["outlets"] < 2
    ]
    for bucket in (central, corroborated, tail):
        rng.shuffle(bucket)
    # Stratify by COUNTRY inside each bucket. Taking the top slice of a shuffled
    # bucket gave Algeria 42 of 200 rows and only 13 in dev - the country with
    # the worst quality problem was the thinnest evidence in the set.
    want = [(central, 0.45), (corroborated, 0.35), (tail, 0.20)]
    picked: list[dict] = []
    for bucket, share in want:
        quota = int(n * share)
        by_country: dict[str, list[dict]] = {}
        for r in bucket:
            by_country.setdefault(r["country"], []).append(r)
        per = max(1, quota // max(len(by_country), 1))
        taken: list[dict] = []
        for rows_c in by_country.values():
            taken.extend(rows_c[:per])
        # Top up from whatever is left if a country could not fill its share.
        if len(taken) < quota:
            rest = [r for r in bucket if r not in taken]
            taken.extend(rest[: quota - len(taken)])
        picked.extend(taken[:quota])
    # Interleave countries and buckets so the labeller is not fed 90 Moroccan
    # `central` stories in a row, which invites pattern-answering.
    rng.shuffle(picked)
    return picked[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mode", default="adversarial",
                    choices=["adversarial", "ranked"],
                    help="adversarial: probe the classifier across the corpus. "
                         "ranked: label complete country-days of what the reader "
                         "actually saw, which is what precision@14 needs.")
    ap.add_argument("--days", type=int, default=5,
                    help="ranked mode: country-days per country")
    args = ap.parse_args()
    if args.mode == "ranked":
        picked = collect_ranked(args.days)
    else:
        picked = sample(collect(), args.n)
    # Version the set. localStorage keys and exported labels carry this, so a
    # rebuilt sample can never silently inherit progress or judgements made
    # against a different set of stories.
    version = hashlib.sha256(
        "|".join(sorted(r["id"] for r in picked)).encode()
    ).hexdigest()[:12]
    payload = {"version": version, "built": _today(), "stories": picked}
    out = WEB_DATA / "labelset.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    from collections import Counter
    print(f"mode={args.mode}: {len(picked)} stories  (version {version})")
    print("  by model verdict:", dict(Counter(r["model_beat"] for r in picked)))
    print("  by country:      ", dict(Counter(r["country"] for r in picked)))
    print("  by split:        ", dict(Counter(r["split"] for r in picked)))
    for c in COUNTRIES:
        sp = Counter(r["split"] for r in picked if r["country"] == c)
        print(f"    {c:9s} dev={sp['dev']:3d} val={sp['val']:3d} test={sp['test']:3d}")
    print(f"  wrote {out.relative_to(ROOT.parent)}")
