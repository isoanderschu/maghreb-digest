"""After the morning build: email the maintainer only when something BIG broke.

One source not running is not an emergency; a page that is broken for the
reader today is, so it can be fixed or explained the same morning. So:
immediate mail only for confirmed outages; everything else goes into the
Saturday report (weekly_report.py).

Immediate email when, for any country built in this run:
  - the build did not finish (no run summary: crashed, timed out, cancelled);
  - Jev was down (its circuit breaker opened, or over 20% of >= 20 calls
    failed) - the page went out unfiltered and unmerged;
  - Google News was down: its requests still failing after the build's
    retries (intake.py) at 2+ outlets of one country, or at outlets in 2+
    countries;
  - X was down: the fetch stopped early (provider unreachable or closed, key
    refused, credit used up), at least half of a country's accounts failed, or
    every account came back empty.
Not emailed: one source or a few X accounts failing, low volume, low credits.

A page that never updated at all (the run did not start, the commit or the
deploy failed, Vercel is down) is caught separately by the freshness check on
the live site (web/app/api/cron/freshness), because nothing inside this run
can report its own absence.

Usage (the workflow's alert job):
  python3 pipeline/notify_run.py --countries '["morocco"]' --dir summaries \
      --run-url https://github.com/... [--publish true]
Exit 1 only when there is a problem AND the email could not be sent, so the
red run (GitHub's own email) is the fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notify  # noqa: E402

NAMES = {"morocco": "Morocco", "algeria": "Algeria", "tunisia": "Tunisia", "iraq": "Iraq"}

X_SILENT_ACCOUNTS = 15   # Iraq alone has 20; its smallest neighbours 5


def x_failure(xr: dict) -> str | None:
    """Why a country's X fetch counts as down, or None."""
    if xr.get("outage"):
        return xr["outage"]
    if xr.get("credits_exhausted"):
        return "the X credit is used up"
    errors, accounts = xr.get("errors", 0), xr.get("accounts", 0)
    if accounts and errors * 2 >= accounts:
        return f"{errors} of {accounts} accounts failed"
    return None


def assess(countries: list[str], folder: Path) -> tuple[list[dict], list[str], list[list[str]]]:
    """(problems, minor notes, table rows). A problem is one email-worthy outage."""
    problems, minor, rows = [], [], []
    gnews_by_country: dict[str, list[str]] = {}
    x_down: dict[str, str] = {}
    x_accounts = x_bought = 0
    for c in countries:
        name = NAMES.get(c, c)
        f = folder / f"run-summary-{c}.json"
        if not f.exists():
            problems.append({"kind": "build", "country": name,
                             "what": f"{name}: the build did not finish",
                             "reader": "the page still shows the previous day's digest"})
            rows.append([name, "-", "-", "build did not finish"])
            continue
        try:
            s = json.loads(f.read_text())
        except ValueError:
            problems.append({"kind": "build", "country": name,
                             "what": f"{name}: the run summary is unreadable",
                             "reader": "unknown - check the page"})
            rows.append([name, "-", "-", "summary unreadable"])
            continue
        jev = s.get("jev") or {}
        ok, failed = jev.get("calls_ok", 0), jev.get("failed", 0)
        share = failed / max(ok + failed, 1)
        if jev.get("breaker_open") or (failed >= 20 and share > 0.2):
            problems.append({"kind": "jev", "country": name,
                             "what": f"{name}: Jev failed ({failed} of {ok + failed} calls)",
                             "reader": "the page is up to date but junk was not filtered "
                                       "and duplicate stories were not merged"})
        down = [x for x in s.get("sources", []) if x.get("degraded")]
        g = [x["name"] for x in down if x.get("failure") == "google_news"]
        if g:
            gnews_by_country[name] = g
        for x in down:
            minor.append(f"{name}: {x['name']} still failing after retries "
                         f"({x.get('carried', 0)} articles carried over from the last run)")
        xr = s.get("x") or {}
        x_accounts += xr.get("accounts", 0)
        x_bought += xr.get("bought", 0)
        why = x_failure(xr)
        if why:
            x_down[name] = why
        elif xr.get("errors"):
            minor.append(f"{name}: {xr['errors']} of {xr['accounts']} X accounts failed")
        st = s.get("stats") or {}
        rows.append([name, str(st.get("visible", "-")), f"{ok}/{ok + failed}",
                     ", ".join(x["name"] for x in down) or "ok"])
    # Answers without a single post, across enough accounts that a quiet day
    # cannot explain it: the provider is up but no longer delivers. Counted on
    # what came back, not on the posts in the window, which yesterday's cache
    # fills for another day. A quick rebuild is safe: each account is asked from
    # 30 minutes before its newest known post, so that post comes back.
    if not x_down and x_accounts >= X_SILENT_ACCOUNTS and x_bought == 0:
        x_down["All countries"] = f"no posts at all from {x_accounts} accounts"
    if x_down:
        problems.append({"kind": "x", "country": ", ".join(x_down),
                         "what": "X posts could not be fetched ("
                                 + "; ".join(f"{k}: {v}" for k, v in x_down.items()) + ")",
                         "reader": "the news is up to date, but new X posts are missing, "
                                   "and so are stories that come only from X"})
    if any(len(v) >= 2 for v in gnews_by_country.values()) or len(gnews_by_country) >= 2:
        affected = "; ".join(f"{k}: {', '.join(v)}" for k, v in gnews_by_country.items())
        problems.append({"kind": "gnews", "country": ", ".join(gnews_by_country),
                         "what": f"Google News was down during the build ({affected})",
                         "reader": "those outlets are missing today, or show only "
                                   "yesterday's articles"})
    return problems, minor, rows


def email(problems: list[dict], minor: list[str], run_url: str) -> tuple[str, str, str]:
    today = datetime.now(timezone.utc).strftime("%-d %b")
    kinds = sorted({p["kind"] for p in problems})
    label = {"build": "build failed", "jev": "Jev down", "gnews": "Google News down",
             "x": "X down"}
    subject = f"Digest problem {today}: " + ", ".join(label[k] for k in kinds)
    items = [f"<b>{notify.esc(p['what'])}</b><br>"
             f"<span style=\"color:{notify.MUTED}\">What readers see: "
             f"{notify.esc(p['reader'])}.</span>" for p in problems]
    sections = [notify.section("What broke", notify.bullets(items))]
    if minor:
        sections.append(notify.section("Also noticed (no action needed today)",
                                       notify.bullets([notify.esc(m) for m in minor])))
    html_body = notify.page(
        subject, "The morning digest build ran into a problem. The pages that "
        "could be built were published anyway.", sections,
        f'Run details: <a href="{notify.esc(run_url)}">{notify.esc(run_url)}</a>')
    text = subject + "\n\n" + "\n".join(
        f"- {p['what']}. What readers see: {p['reader']}." for p in problems)
    if minor:
        text += "\n\nAlso noticed:\n" + "\n".join(f"- {m}" for m in minor)
    text += f"\n\nRun details: {run_url}\n"
    return subject, html_body, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", required=True)
    ap.add_argument("--dir", default="summaries")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--publish", default="true")
    args = ap.parse_args()
    countries = json.loads(args.countries)
    problems, minor, rows = assess(countries, Path(args.dir))

    sent, detail = None, ""
    if problems and args.publish != "false":
        subject, html_body, text = email(problems, minor, args.run_url)
        sent, detail = notify.send(subject, html_body, text)
        print(f"alert email: {'accepted by Resend ' + detail if sent else 'NOT SENT - ' + detail}")

    table = ("| country | visible stories | Jev ok/total | sources still failing |\n"
             "|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows))
    head = ("## Problems: " + "; ".join(p["what"] for p in problems)) if problems \
        else "## No outage"
    if sent is not None:
        head += f"\n\nAlert email {'sent' if sent else 'NOT sent: ' + detail}"
    summary = head + "\n\n" + table + "\n" + (
        "\n**Minor:**\n" + "\n".join(f"- {m}" for m in minor) + "\n" if minor else "")
    print(summary)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(summary)
    # For the weekly report: what this run's alert step concluded.
    Path("alert-result.json").write_text(json.dumps({
        "problems": problems, "minor": minor, "email_sent": sent, "detail": detail}))
    sys.exit(1 if problems and not sent and args.publish != "false" else 0)


if __name__ == "__main__":
    main()
