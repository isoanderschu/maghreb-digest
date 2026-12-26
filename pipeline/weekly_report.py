"""The Saturday email: how the digest did this week.

One email a week, nicely formatted, with stories per day, when the run
fired, what it cost, whether an alert went out, the problems, and the
sources per country:

- STORIES AND SOURCES come from git: the snapshot each country published per
  day (web/data/<country>.json in the digest-bot commits). That is what the
  reader saw, and it reaches back before the run summaries existed. The last
  snapshot of a day counts; a rebuild replaces the morning one.
- TIMES, OUTCOMES, ALERTS come from the GitHub API (the digest workflow's runs
  and jobs) and each run's alert-result artifact.
- COSTS come from each build's run-summary artifact (run.py) and are
  ESTIMATES: list prices times tokens, X from the credit balance. A run with
  no summary is "unknown", never zero. Spend counts every run, rebuilds too.
- CREDIT LEFT: X and DeepInfra report their balance. TypeSafe
  and Anthropic do not (no endpoint; Anthropic's Admin API is closed to
  individual accounts), so those two count down from the dashboard balance in
  config/credits.json. Each report leaves what it arrived at in a
  `credits-state` artifact for the next one. Runway is the balance at this
  week's spending.
- Stories are not summed over the week: each day's page covers 36 hours (48 before 14 Oct), so
  consecutive days overlap.

Runs in GitHub Actions (weekly-report.yml) with gh and a full git history:
  python3 pipeline/weekly_report.py [--days 7] [--out report.html] [--send]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import os
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import notify  # noqa: E402
import x_api  # noqa: E402
from notify import BAD, GOOD, MUTED, WARN, color, esc  # noqa: E402

REPO = os.getenv("GITHUB_REPOSITORY", "isoanderschu/maghreb-digest")
COUNTRIES = ["morocco", "algeria", "tunisia", "iraq"]
NAMES = {"morocco": "Morocco", "algeria": "Algeria", "tunisia": "Tunisia", "iraq": "Iraq"}
BERLIN = ZoneInfo("Europe/Berlin")
ROOT = Path(__file__).resolve().parent.parent
HAIKU = "claude-haiku-4-5"
LOW_RUNWAY_DAYS = 21
CREDITS = ROOT / "pipeline" / "config" / "credits.json"
CREDIT_STATE = "credits-state.json"


def sh(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True, cwd=ROOT).stdout


def berlin(iso: str | None) -> datetime | None:
    if not iso:
        return None
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(BERLIN)


# ---- what readers saw: the published snapshots in git ----------------------

def snapshots(since: date) -> dict[tuple[str, str], dict]:
    """(country, digest_date) -> the last snapshot published for that day."""
    log = sh("git", "log", f"--since={since.isoformat()}", "--reverse",
             "--format=%H %cI", "--", "web/data")
    out: dict[tuple[str, str], dict] = {}
    for line in log.splitlines():
        sha, when = line.split(" ", 1)
        for c in COUNTRIES:
            try:
                d = json.loads(sh("git", "show", f"{sha}:web/data/{c}.json"))
            except (subprocess.CalledProcessError, ValueError):
                continue
            day = d.get("digest_date")
            if not day:
                continue
            prev = out.get((c, day))
            # Same file unchanged in a later commit: keep the first publish time.
            if prev and prev["generated_at"] == d.get("generated_at"):
                continue
            out[(c, day)] = {
                "generated_at": d.get("generated_at"), "committed_at": when,
                "first_committed_at": (prev or {}).get("first_committed_at", when),
                "stats": d.get("stats") or {}, "sources": d.get("source_health") or [],
                "rebuilt": bool(prev),
                # The day's FIRST page, which readers saw until any rebuild.
                "morning_sources": (prev or {}).get("morning_sources",
                                                    d.get("source_health") or []),
            }
    return out


# ---- what ran: workflow runs, jobs and their artifacts ---------------------

def runs(since: date, tmp: Path) -> list[dict]:
    rows = json.loads(sh("gh", "run", "list", "-R", REPO, "--workflow", "digest.yml",
                         "--limit", "100", "--json",
                         "databaseId,event,createdAt,updatedAt,conclusion,status"))
    out = []
    for r in rows:
        created = datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00"))
        if created.date() < since:
            continue
        rid = str(r["databaseId"])
        jobs = json.loads(sh("gh", "run", "view", rid, "-R", REPO, "--json", "jobs"))["jobs"]
        builds = [j for j in jobs if j["name"].startswith("build")]
        built = [j for j in builds if j.get("conclusion") not in ("skipped", None)]
        folder = tmp / rid
        try:
            sh("gh", "run", "download", rid, "-R", REPO, "-D", str(folder),
               "-p", "run-summary-*", "-p", "alert-result")
        except subprocess.CalledProcessError:
            pass                       # older runs have neither; that is "unknown"
        summaries = {}
        for f in folder.glob("**/run-summary-*.json"):
            try:
                s = json.loads(f.read_text())
                summaries[s["country"]] = s
            except (ValueError, KeyError):
                continue
        alert = None
        for f in folder.glob("**/alert-result.json"):
            try:
                alert = json.loads(f.read_text())
            except ValueError:
                pass
        alert_job = next((j for j in jobs if j["name"] in ("alert", "jev-alert")), None)
        commit_job = next((j for j in jobs if j["name"] == "commit"), None)
        out.append({
            "id": rid, "event": r["event"], "created": berlin(r["createdAt"]),
            "conclusion": r.get("conclusion"), "status": r.get("status"),
            "built": [j["name"][7:-1] for j in built],
            "failed": [j["name"][7:-1] for j in built if j.get("conclusion") != "success"],
            "published_at": berlin((commit_job or {}).get("completedAt"))
            if commit_job and commit_job.get("conclusion") == "success" else None,
            "summaries": summaries, "alert": alert,
            "log_costs": log_costs(rid) if set(b["name"][7:-1] for b in built) - set(summaries)
            else {},
            "alert_red": bool(alert_job and alert_job.get("conclusion") == "failure"),
        })
    return sorted(out, key=lambda r: r["created"])


# COSTS FROM THE LOG, for builds that left no run summary: every run before
# the summaries existed (4 Oct), and any build that crashed before writing
# one. The build has always printed its spend lines; these are the same
# figures, read back from GitHub's log (kept 90 days).
_NUM = r"\$([0-9.]+(?:e-?[0-9]+)?)"
_LOG_COST = [
    ("jev", re.compile(r"junk gate: \d+/\d+ calls ok.*?\(" + _NUM + r"\)")),
    ("jev", re.compile(r"jev merge: .*? " + _NUM + ",")),
    ("jev", re.compile(r"x-attach: .*? " + _NUM + ",")),
    ("ai", re.compile(r"llm: total " + _NUM)),
]
_LOG_X = re.compile(r"x: bought .*?" + re.escape(x_api.NAME)
                    + r" balance ([0-9,]+)(?: \(-([0-9,]+) this run\))?")


def log_costs(rid: str) -> dict[str, dict]:
    """country -> {jev, ai, x, credits_after} from one run's log; {} if the
    log is gone."""
    try:
        log = sh("gh", "run", "view", rid, "-R", REPO, "--log")
    except subprocess.CalledProcessError:
        return {}
    out: dict[str, dict] = {}
    for line in log.splitlines():
        m = re.match(r"build \((\w+)\)\t", line)
        if not m:
            continue
        row = out.setdefault(m.group(1), {"jev": 0.0, "ai": 0.0, "x": 0.0,
                                          "credits_after": None})
        for kind, rx in _LOG_COST:
            hit = rx.search(line)
            if hit:
                row[kind] += float(hit.group(1))
        hit = _LOG_X.search(line)
        if hit:
            row["credits_after"] = int(hit.group(1).replace(",", ""))
            if hit.group(2):
                row["x"] += int(hit.group(2).replace(",", "")) / x_api.CREDITS_PER_USD
    return out


def run_cost(r: dict) -> tuple[float, float, float, bool]:
    """(jev, ai, x, complete) for one run: the run summary per country, else
    the figures from the log; complete=False if a built country has neither."""
    jev = ai = x = 0.0
    covered = set()
    for c in r["built"]:
        s = r["summaries"].get(c)
        if s:
            jev += (s.get("jev") or {}).get("usd") or 0
            ai += s.get("llm_usd") or 0
            x += (s.get("x") or {}).get("usd") or 0
            covered.add(c)
        elif c in r["log_costs"]:
            lc = r["log_costs"][c]
            jev, ai, x = jev + lc["jev"], ai + lc["ai"], x + lc["x"]
            covered.add(c)
    return jev, ai, x, set(r["built"]) <= covered


def haiku_cost(r: dict) -> float:
    """The part of a run's AI cost that went to Anthropic."""
    return sum(((s.get("llm") or {}).get(HAIKU) or {}).get("usd") or 0
               for s in r["summaries"].values())


JEV_ON_TYPESAFE = os.getenv("DIGEST_JEV_ROUTE", "").strip().lower() == "typesafe"


def vercel_left() -> float | None:
    """Vercel AI Gateway's balance (GET /v1/credits). Jev goes through Vercel
    again since 15/11 unless the repo variable DIGEST_JEV_ROUTE is "typesafe"."""
    key = os.getenv("AI_GATEWAY_API_KEY")
    if not key:
        return None
    req = urllib.request.Request("https://ai-gateway.vercel.sh/v1/credits",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return float(json.load(r)["balance"])
    except Exception as exc:  # noqa: BLE001 - a missing figure must not stop the report
        print(f"vercel balance: {type(exc).__name__}: {exc}")
        return None


def deepinfra_left() -> float | None:
    """DeepInfra's balance: Stripe keeps credit as a negative number, and
    `recent` is the usage not yet taken off it. Checked 31/10 against the
    dashboard: -2.75 and 0.94 there, $1.81 shown."""
    key = os.getenv("DEEPINFRA_API_KEY")
    if not key:
        return None
    req = urllib.request.Request("https://api.deepinfra.com/payment/checklist",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
        return -float(d["stripe_balance"]) - float(d["recent"])
    except Exception as exc:  # noqa: BLE001 - a missing figure must not stop the report
        print(f"deepinfra balance: {type(exc).__name__}: {exc}")
        return None


def credit_anchors() -> dict[str, dict]:
    """provider -> {usd, as_of}: the newest of the last report's figure and the
    dashboard figure in config/credits.json, so a top-up entered there wins."""
    anchors = json.loads(CREDITS.read_text())
    saved: dict = {}
    rows = json.loads(sh("gh", "run", "list", "-R", REPO, "--workflow", "weekly-report.yml",
                         "--limit", "10", "--json", "databaseId,conclusion"))
    for r in rows:
        if r.get("conclusion") != "success":
            continue
        with tempfile.TemporaryDirectory() as t:
            try:
                sh("gh", "run", "download", str(r["databaseId"]), "-R", REPO, "-D", t,
                   "-n", "credits-state")
            except subprocess.CalledProcessError:
                continue
            saved = json.loads((Path(t) / CREDIT_STATE).read_text())
        break
    out = {}
    for name in ("typesafe", "anthropic"):
        a, b = anchors[name], saved.get(name)
        newer = b and datetime.fromisoformat(b["as_of"]) > datetime.fromisoformat(a["as_of"])
        out[name] = b if newer else a
    return out


def runway(left: float | None, weekly: float, today: date) -> tuple[str, int | None]:
    """How long a balance lasts at this week's spending: (text, days)."""
    if left is None:
        return "?", None
    if weekly <= 0:
        return "no spending this week", None
    days = int(left / (weekly / 7))
    return f"{days} days (about {(today + timedelta(days=days)).strftime('%-d %b')})", days


def plain(fragment: str) -> str:
    """An HTML fragment as plain text, for the text/plain part."""
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def money(v: float) -> str:
    return f"${v:.2f}" if v >= 0.995 else f"{v * 100:.1f}¢"


# ---- the report -------------------------------------------------------------

def build(days: int) -> tuple[str, str, str]:
    today = datetime.now(BERLIN).date()
    day_list = [today - timedelta(days=i) for i in range(days - 1, -1, -1)]
    since = day_list[0] - timedelta(days=1)
    anchors = credit_anchors()
    earliest = min(datetime.fromisoformat(a["as_of"]).date() for a in anchors.values())
    with tempfile.TemporaryDirectory() as t:
        snaps = snapshots(since)
        all_runs = runs(min(since, earliest), Path(t))
    by_day: dict[date, list[dict]] = defaultdict(list)
    for r in all_runs:
        by_day[r["created"].date()].append(r)

    problems: list[str] = []
    mornings, totals = [], {"jev": 0.0, "ai": 0.0, "x": 0.0, "haiku": 0.0}
    incomplete_cost = False
    alerts_sent = 0
    for d in day_list:
        rs = [r for r in by_day.get(d, []) if r["built"]]
        skipped = [r for r in by_day.get(d, []) if not r["built"]]
        cost_j = cost_a = cost_x = 0.0
        complete = True
        for r in rs:
            j, a, x, ok = run_cost(r)
            cost_j, cost_a, cost_x = cost_j + j, cost_a + a, cost_x + x
            totals["haiku"] += haiku_cost(r)
            complete &= ok
        totals["jev"] += cost_j; totals["ai"] += cost_a; totals["x"] += cost_x
        incomplete_cost |= not complete and bool(rs)
        if not rs:
            cost_cell = "-"
        elif not any(r["summaries"] or r["log_costs"] for r in rs):
            cost_cell = "?"
        else:
            cost_cell = money(cost_j + cost_a + cost_x) + ("" if complete else "*")
        if not rs:
            mornings.append([esc(d.strftime("%a %-d %b")), color("no run", BAD, True),
                             "-", "-", "-", "-"])
            problems.append(f"{d.strftime('%a %-d %b')}: no digest build ran"
                            + (" (the backup check ran and skipped)" if skipped else ""))
            continue
        # The morning run: the first one that published (not a test build).
        first = next((r for r in rs if r["published_at"]), rs[0])
        alert_bits = []
        for r in rs:
            a = r["alert"]
            if a and a.get("problems"):
                alert_bits.append(", ".join({"build": "build failed", "jev": "Jev down", "gnews": "Google News down", "x": "X down"}.get(p["kind"], p["kind"]) for p in a["problems"]))
                alerts_sent += 1 if a.get("email_sent") else 0
            elif r["alert_red"] and not a:
                alert_bits.append("yes (red run)")
                alerts_sent += 1
        failed = sorted(first["failed"])
        result = (color("all built", GOOD) if not failed
                  else color("failed: " + ", ".join(NAMES.get(c, c) for c in failed), BAD, True))
        extra = (f" +{len(rs) - 1} more run" + ("s" if len(rs) > 2 else "")) if len(rs) > 1 else ""
        mornings.append([
            esc(d.strftime("%a %-d %b")),
            esc(first["created"].strftime("%H:%M")) + color(esc(extra), MUTED),
            esc(first["published_at"].strftime("%H:%M")) if first["published_at"] else color("-", BAD),
            result,
            color(esc("; ".join(alert_bits)), BAD, True) if alert_bits else color("none", MUTED),
            esc(cost_cell),
        ])
        for r in rs:
            if r["alert"] and r["alert"].get("problems"):
                for p in r["alert"]["problems"]:
                    problems.append(f"{d.strftime('%a %-d %b')}: {esc(p['what'])} - "
                                    f"{esc(p['reader'])}")
        if failed:
            problems.append(f"{d.strftime('%a %-d %b')}: the morning build failed for "
                            + ", ".join(NAMES.get(c, c) for c in failed))
        for r in rs:
            if r is not first and r["failed"]:
                problems.append(f"{d.strftime('%a %-d %b')}: a later run ({r['created']:%H:%M}) "
                                "failed for " + ", ".join(NAMES.get(c, c) for c in r["failed"])
                                + "; the page it would have replaced stayed up")

    # Stories per country and day (what was on the page at the end of the day).
    story_rows = []
    for c in COUNTRIES:
        cells = [esc(NAMES[c])]
        first_day = min((day for (cc, day) in snaps if cc == c), default=None)
        for d in day_list:
            s = snaps.get((c, d.isoformat()))
            if not s and (first_day is None or d.isoformat() < first_day):
                cells.append(color("not live yet", MUTED))
                continue
            if not s:
                cells.append(color("not updated", BAD, True))
                problems.append(f"{d.strftime('%a %-d %b')}: {NAMES[c]} page was not updated")
                continue
            st = s["stats"]
            cells.append(f"<b>{esc(st.get('visible', '?'))}</b>"
                         + color(f" / {esc(st.get('articles', '?'))}", MUTED)
                         + (color(" ↻", WARN) if s["rebuilt"] else ""))
        story_rows.append(cells)

    # Sources per country: articles fetched per outlet per day.
    source_sections = []
    for c in COUNTRIES:
        per: dict[str, dict[date, dict]] = defaultdict(dict)
        names: dict[str, str] = {}
        for d in day_list:
            s = snaps.get((c, d.isoformat()))
            for h in (s or {}).get("sources", []):
                per[h["id"]][d] = h
                names[h["id"]] = h["name"]
        # Outlets that were missing from the MORNING page but fixed by a rebuild.
        for d in day_list:
            s = snaps.get((c, d.isoformat()))
            if not s or not s["rebuilt"]:
                continue
            late = {h["id"]: h["count"] for h in s["sources"]}
            lost = [h["name"] for h in s["morning_sources"]
                    if h["count"] == 0 and late.get(h["id"], 0) >= 5]
            if lost:
                problems.append(f"{d.strftime('%a %-d %b')}: {NAMES[c]} morning page was missing "
                                f"{esc(', '.join(lost))}; fixed by a rebuild")
        rows = []
        for sid, by in per.items():
            counts = [by[d]["count"] for d in day_list if d in by]
            med = statistics.median(counts) if counts else 0
            cells = [esc(names[sid])]
            for d in day_list:
                h = by.get(d)
                if h is None:
                    cells.append(color("-", MUTED)); continue
                n = h["count"]
                txt = esc(n)
                if h.get("carried"):
                    txt = f"{esc(h.get('fresh', n - h['carried']))}+{esc(h['carried'])}"
                if h.get("degraded"):
                    cells.append(color(txt + " ⚠", BAD, True))
                    problems.append(f"{d.strftime('%a %-d %b')}: {NAMES[c]} - {esc(names[sid])} "
                                    f"failed ({esc(h.get('reason', 'still failing after retries'))})")
                elif n == 0 and med >= 5:
                    cells.append(color("0", BAD, True))
                    problems.append(f"{d.strftime('%a %-d %b')}: {NAMES[c]} - {esc(names[sid])} "
                                    f"delivered 0 (usually about {med:.0f})")
                elif n == 0:
                    cells.append(color("0", MUTED))
                else:
                    cells.append(txt)
            cells.append(color(f"{med:.0f}", MUTED))
            rows.append(cells)
        if rows:
            source_sections.append(
                f'<p style="font-size:13px;font-weight:600;margin:12px 0 4px">{esc(NAMES[c])}</p>'
                + notify.table(["Outlet"] + [d.strftime("%a") for d in day_list] + ["median"], rows))

    # Credits and spend.
    latest_x = None
    for r in reversed(all_runs):
        # Only the current provider's readings: another one's credits have
        # another value.
        vals = [s["x"]["credits_after"] for s in r["summaries"].values()
                if (s.get("x") or {}).get("provider") == x_api.NAME
                and s["x"].get("credits_after") is not None]
        latest_x = min(vals) if vals else None
        if latest_x is None:
            vals = [lc["credits_after"] for lc in r["log_costs"].values()
                    if lc.get("credits_after") is not None]
            latest_x = min(vals) if vals else None
        if latest_x is not None:
            break
    jev_failed = sum((s.get("jev") or {}).get("failed", 0)
                     for r in all_runs for s in r["summaries"].values())
    if latest_x is not None and latest_x < x_api.LOW_CREDITS:
        problems.append(f"X ({x_api.NAME}) credits are low: {latest_x:,} left "
                        f"(about ${latest_x / x_api.CREDITS_PER_USD:.2f}) - top up soon")
    # X: each run's own before/after misses most of the drop, because the
    # balance updates late (10.3¢ against a real 25¢, 25-31 Oct). The week's
    # figure is the fall in the balance across the whole week.
    readings = sorted(
        (s["started_at"], v)
        for r in all_runs if r["created"].date() >= day_list[0]
        for s in r["summaries"].values()
        for v in ((s.get("x") or {}).get("credits_before"), (s.get("x") or {}).get("credits_after"))
        if v is not None and s.get("started_at") and s["x"].get("provider") == x_api.NAME)
    if len(readings) > 1:
        totals["x"] = max(totals["x"], (readings[0][1] - readings[-1][1]) / x_api.CREDITS_PER_USD)

    # What is left at TypeSafe and Anthropic: the last known balance minus every
    # run since that moment.
    now = datetime.now(timezone.utc)
    left = {}
    for name, cost in (("typesafe", lambda r: run_cost(r)[0]), ("anthropic", haiku_cost)):
        since_anchor = datetime.fromisoformat(anchors[name]["as_of"])
        left[name] = anchors[name]["usd"] - sum(cost(r) for r in all_runs
                                                if r["created"] >= since_anchor)
    Path(CREDIT_STATE).write_text(json.dumps(
        {name: {"usd": round(v, 5), "as_of": now.isoformat()} for name, v in left.items()}))
    qwen_week = totals["ai"] - totals["haiku"]
    balances = [
        (("Jev (TypeSafe)", totals["jev"], left["typesafe"]) if JEV_ON_TYPESAFE
         else ("Jev (Vercel)", totals["jev"], vercel_left())),
        ("Qwen (DeepInfra)", qwen_week, deepinfra_left()),
        ("Haiku (Anthropic)", totals["haiku"], left["anthropic"]),
        (f"X posts ({x_api.NAME})", totals["x"],
         latest_x / x_api.CREDITS_PER_USD if latest_x is not None else None),
    ]

    total = totals["jev"] + totals["ai"] + totals["x"]
    have_costs = any(r["summaries"] or r["log_costs"] for r in all_runs)
    m = (lambda v: esc(money(v))) if have_costs else (lambda v: "?")
    cost_rows = []
    for name, weekly, usd in balances:
        text, days = runway(usd, weekly, today)
        cost_rows.append([esc(name), m(weekly), f"${usd:.2f}" if usd is not None else "?",
                          color(esc(text), BAD, True)
                          if days is not None and days < LOW_RUNWAY_DAYS else esc(text)])
        if days is not None and days < LOW_RUNWAY_DAYS:
            problems.append(f"{esc(name)}: credit runs out in about {days} days "
                            f"(${usd:.2f} left) - top up soon")
    cost_rows.append(["<b>Total</b>", f"<b>{m(total)}</b>", "", ""])
    cost_note = ("Estimates from token counts and list prices. Credit left: X, DeepInfra "
                 + ("" if JEV_ON_TYPESAFE else "and Vercel (Jev) ")
                 + "report it; " + ("Jev and Haiku count" if JEV_ON_TYPESAFE else "Haiku counts")
                 + " down from the dashboard balance in "
                 "pipeline/config/credits.json, so put a top-up there. Runway is the balance "
                 "at this week's spending. "
                 + ("* Some runs left no cost record at all (a build that crashed early), "
                    "so the true total is a little higher. " if incomplete_cost else ""))

    live_from = {c: min((day for (cc, day) in snaps if cc == c), default="9999") for c in COUNTRIES}
    published_days = sum(1 for d in day_list
                         if all((c, d.isoformat()) in snaps for c in COUNTRIES
                                if live_from[c] <= d.isoformat()))
    title = f"Digest week {day_list[0].strftime('%-d %b')} – {day_list[-1].strftime('%-d %b')}"
    verdict = (color("All good", GOOD, True) if not problems
               else color(f"{len(problems)} thing{'s' if len(problems) != 1 else ''} to look at",
                          WARN, True))
    intro = (f"{verdict} · all four pages updated on {published_days} of {len(day_list)} days · "
             f"{alerts_sent} alert email{'s' if alerts_sent != 1 else ''} · "
             + (f"about {esc(money(total))} spent" if have_costs else "cost not recorded yet")
             + (f" · {jev_failed} failed Jev calls" if jev_failed else ""))
    sections = [
        notify.section("Mornings", notify.table(
            ["Day", "Run fired", "Pages live", "Result", "Alert", "Cost"], mornings)
            + f'<p style="font-size:12px;color:{MUTED};margin:2px 0">Berlin time. "Run fired" is '
              "the first build that published; more runs are rebuilds or tests. Cost covers "
              "every run that day; ? = not recorded, * = partly recorded.</p>"),
        notify.section("Stories on the page", notify.table(
            ["Country"] + [d.strftime("%a %-d") for d in day_list], story_rows)
            + f'<p style="font-size:12px;color:{MUTED};margin:2px 0">Visible stories / articles, '
              "as the page stood at the end of the day. ↻ = rebuilt that day. Each page covers "
              "36 hours, so days overlap.</p>"),
        notify.section("Problems", notify.bullets(problems)),
        notify.section("Cost and credit", notify.table(
            ["", "This week", "Credit left", "Runway"], cost_rows)
                       + f'<p style="font-size:12px;color:{MUTED};margin:2px 0">{cost_note}</p>'),
        notify.section("Sources (articles fetched per day)", "".join(source_sections)
                       + f'<p style="font-size:12px;color:{MUTED};margin:2px 0">'
                         "12+30 = 12 fetched today plus 30 carried over from the day before. "
                         "⚠ = still failing after the build's retries.</p>"),
    ]
    html_body = notify.page(title, intro, sections,
                            f'Site: <a href="https://maghreb-and-iraq-news-digest.vercel.app">'
                            f'maghreb-and-iraq-news-digest.vercel.app</a> · Runs: '
                            f'<a href="https://github.com/{REPO}/actions/workflows/digest.yml">'
                            f'GitHub Actions</a>')
    text = (f"{title}\n\n"
            f"All four pages updated on {published_days} of {len(day_list)} days; "
            f"{alerts_sent} alert email(s); "
            + (f"about {money(total)} spent.\n\n" if have_costs else "cost not recorded yet.\n\n")
            + "Problems:\n" + ("\n".join(f"- {plain(p)}" for p in problems) if problems else "- none")
            + "\n\n(The full tables are in the HTML version of this email.)\n")
    return title, html_body, text


def already_sent_this_week() -> bool:
    """True if any run of this workflow already SENT the report this ISO week
    (it leaves a `weekly-sent` artifact). Checked only by automatic runs - the
    Vercel cron dispatch and GitHub's own late schedule, which both fire on a
    Saturday - so they never send twice; a manual run always sends."""
    rows = json.loads(sh("gh", "run", "list", "-R", REPO, "--workflow", "weekly-report.yml",
                         "--limit", "20", "--json", "databaseId,createdAt,conclusion"))
    me = os.getenv("GITHUB_RUN_ID")
    week = datetime.now(timezone.utc).isocalendar()[:2]
    for r in rows:
        created = datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00"))
        if (str(r["databaseId"]) == me or r.get("conclusion") != "success"
                or created.isocalendar()[:2] != week):
            continue
        names = json.loads(sh("gh", "api", f"repos/{REPO}/actions/runs/{r['databaseId']}/artifacts",
                              "--jq", "[.artifacts[].name]"))
        if "weekly-sent" in names:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", default="weekly-report.html")
    ap.add_argument("--send", action="store_true")
    args = ap.parse_args()
    automatic = (os.getenv("GITHUB_EVENT_NAME") == "schedule"
                 or os.getenv("REPORT_TRIGGER") == "cron")
    if args.send and automatic and already_sent_this_week():
        print("weekly report already sent this week by a scheduled run - skipping")
        return
    title, html_body, text = build(args.days)
    Path(args.out).write_text(html_body)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(html_body)
    if args.send:
        ok, detail = notify.send(title, html_body, text)
        print(f"email: {'accepted by Resend ' + detail if ok else 'NOT SENT - ' + detail}")
        if ok:
            # The marker the next automatic run looks for (already_sent_this_week).
            Path("weekly-sent.txt").write_text(f"{title}\n{detail}\n")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
