"""Email to Tonio, and the small HTML kit the alert and weekly emails share.

Sent through Resend (resend.com) with a sending-only API key, from Resend's
shared onboarding address to the address on the account - no domain to set
up. Chosen with Codex (bridge thread weekly-report-and-alerts) over a Gmail
app password, which would open the whole mailbox if it leaked.

Configuration, as GitHub Actions secrets (and the same names on Vercel for
the freshness check, web/app/api/cron/freshness):
  RESEND_API_KEY   a Resend key with "Sending access" only
  ALERT_EMAIL_TO   where the mail goes (comma-separated for several)

send() never raises; it says whether the provider ACCEPTED the message,
which is not proof of delivery.
"""
from __future__ import annotations

import html
import json
import os
import urllib.error
import urllib.request

API = "https://api.resend.com/emails"
SENDER = os.getenv("ALERT_EMAIL_FROM", "Maghreb digest <onboarding@resend.dev>")

# Email clients ignore <style> blocks unevenly; everything is inline.
FONT = "font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
INK, MUTED, LINE, BAD, WARN, GOOD = "#1f2328", "#6e7781", "#d8dee4", "#b42318", "#9a6700", "#1a7f37"


def send(subject: str, html_body: str, text_body: str) -> tuple[bool, str]:
    key, to = os.getenv("RESEND_API_KEY"), os.getenv("ALERT_EMAIL_TO")
    if not key or not to:
        return False, "RESEND_API_KEY or ALERT_EMAIL_TO is not set"
    body = json.dumps({
        "from": SENDER, "to": [t.strip() for t in to.split(",") if t.strip()],
        "subject": subject, "html": html_body, "text": text_body,
    }).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "User-Agent": "maghreb-digest-notify/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return True, str(json.load(r).get("id", ""))
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}: {exc.read()[:300].decode(errors='replace')}"
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return False, f"{type(exc).__name__}: {exc}"


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def page(title: str, intro: str, sections: list[str], footer: str = "") -> str:
    return (
        f'<div style="{FONT};color:{INK};max-width:760px;margin:0 auto;padding:8px 4px">'
        f'<h1 style="font-size:20px;margin:0 0 6px">{esc(title)}</h1>'
        f'<p style="font-size:14px;color:{MUTED};margin:0 0 18px">{intro}</p>'
        + "".join(sections)
        + (f'<p style="font-size:12px;color:{MUTED};margin-top:24px">{footer}</p>' if footer else "")
        + "</div>")


def section(heading: str, inner: str) -> str:
    return (f'<h2 style="font-size:16px;margin:22px 0 8px;padding-bottom:4px;'
            f'border-bottom:1px solid {LINE}">{esc(heading)}</h2>{inner}')


def table(headers: list[str], rows: list[list[str]], align_right_from: int = 1) -> str:
    """Cells are HTML already (use esc() for text); headers are text."""
    th = "".join(
        f'<th style="text-align:{"left" if i < align_right_from else "right"};'
        f'padding:4px 8px;font-size:12px;color:{MUTED};font-weight:600;'
        f'border-bottom:1px solid {LINE};white-space:nowrap">{esc(h)}</th>'
        for i, h in enumerate(headers))
    trs = "".join(
        "<tr>" + "".join(
            f'<td style="text-align:{"left" if i < align_right_from else "right"};'
            f'padding:4px 8px;font-size:13px;border-bottom:1px solid #f0f2f4;'
            f'white-space:nowrap">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows)
    return (f'<table style="border-collapse:collapse;width:100%;margin:0 0 6px">'
            f"<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")


def color(text: str, c: str, bold: bool = False) -> str:
    return f'<span style="color:{c}{";font-weight:600" if bold else ""}">{text}</span>'


def bullets(items: list[str]) -> str:
    if not items:
        return f'<p style="font-size:14px;color:{GOOD};margin:0">Nothing to report.</p>'
    return ('<ul style="font-size:14px;margin:0;padding-left:20px">'
            + "".join(f'<li style="margin:3px 0">{i}</li>' for i in items) + "</ul>")
