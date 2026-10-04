import { NextRequest, NextResponse } from "next/server";

/** Morning freshness check: is every country page actually showing today?
 *
 *  Tonio, 2026-10-04: an email when the page is broken for his mother today.
 *  The build's own alert (pipeline/notify_run.py) cannot report a run that
 *  never started, a commit that failed or a deploy that broke - so this route
 *  reads the LIVE pages instead, the way a reader gets them (Codex, bridge
 *  thread weekly-report-and-alerts). Each country page carries an invisible
 *  <meta name="digest-date"> (app/[country]/page.tsx); anything other than
 *  today's date, an error, or zero visible stories is a miss.
 *
 *  WHEN: 08:xx Berlin, all year - about two hours after the 06:xx build, so a
 *  slow build is not reported. Vercel Cron runs in UTC with hour precision on
 *  Hobby, so two jobs are scheduled (06:00 and 07:00 UTC) and only the one in
 *  Berlin's 08:00 hour checks, as in api/cron/digest.
 *
 *  If this route itself cannot run (Vercel down, cron broken), nothing here
 *  can say so. It therefore pings a healthchecks.io check on every run, and
 *  healthchecks.io emails Tonio when a day passes without a ping.
 *
 *  Configuration, as environment variables on the deployment:
 *    CRON_SECRET      as for api/cron/digest
 *    RESEND_API_KEY   sending-only Resend key - the one the feedback form uses
 *                     (web/.env.production), so nothing new to set up
 *    ALERT_EMAIL_TO   where the alert goes; defaults to the feedback inbox
 *    HEALTHCHECK_URL  the healthchecks.io ping URL (optional)
 *  ?force=1 runs the check outside the 08:00 hour, for testing.
 */
const COUNTRIES = ["morocco", "algeria", "tunisia", "iraq"];
const NAMES: Record<string, string> = {
  morocco: "Morocco", algeria: "Algeria", tunisia: "Tunisia", iraq: "Iraq",
};

type Check = { country: string; ok: boolean; date: string | null; visible: number | null; error?: string };

function meta(html: string, name: string): string | null {
  const m = html.match(new RegExp(`<meta[^>]+name="${name}"[^>]+content="([^"]*)"`));
  return m ? m[1] : null;
}

async function check(origin: string, country: string, today: string): Promise<Check> {
  try {
    const r = await fetch(`${origin}/${country}`, { cache: "no-store" });
    if (!r.ok) return { country, ok: false, date: null, visible: null, error: `HTTP ${r.status}` };
    const html = await r.text();
    const date = meta(html, "digest-date");
    const visible = Number(meta(html, "digest-visible") ?? "NaN");
    const ok = date === today && Number.isFinite(visible) && visible > 0;
    return { country, ok, date, visible: Number.isFinite(visible) ? visible : null };
  } catch (e) {
    return { country, ok: false, date: null, visible: null, error: String(e).slice(0, 120) };
  }
}

async function sendEmail(stale: Check[], today: string, origin: string): Promise<string> {
  const key = process.env.RESEND_API_KEY;
  // Same inbox as the feedback form (api/feedback) unless set otherwise.
  const to = process.env.ALERT_EMAIL_TO || process.env.FEEDBACK_TO || "tonio.isenschmid@gmail.com";
  if (!key) return "not configured";
  const lines = stale.map((c) => {
    const why = c.error
      ? `the page did not load (${c.error})`
      : c.date && c.date !== today
        ? `it still shows the digest of ${c.date}`
        : "it shows no stories";
    return { text: `${NAMES[c.country]}: ${why}`, href: `${origin}/${c.country}` };
  });
  const subject = `Digest not updated today: ${stale.map((c) => NAMES[c.country]).join(", ")}`;
  const html =
    `<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1f2328;max-width:640px">` +
    `<h1 style="font-size:20px;margin:0 0 8px">${subject}</h1>` +
    `<p style="font-size:14px;color:#6e7781">Checked the live site at ${new Date().toISOString().slice(11, 16)} UTC. ` +
    `Readers see an old or empty page for:</p><ul style="font-size:14px">` +
    lines.map((l) => `<li><a href="${l.href}">${l.text}</a></li>`).join("") +
    `</ul><p style="font-size:13px;color:#6e7781">Usual causes: the morning build did not start or failed ` +
    `(see GitHub Actions), or the Vercel deploy failed.</p></div>`;
  const r = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      from: process.env.ALERT_EMAIL_FROM || "Maghreb digest <onboarding@resend.dev>",
      to: to.split(",").map((t) => t.trim()).filter(Boolean),
      subject,
      html,
      text: `${subject}\n\n` + lines.map((l) => `- ${l.text} (${l.href})`).join("\n"),
    }),
  });
  return r.ok ? "sent" : `failed: HTTP ${r.status}`;
}

export async function GET(req: NextRequest) {
  const secret = process.env.CRON_SECRET;
  if (!secret || req.headers.get("authorization") !== `Bearer ${secret}`) {
    return NextResponse.json({ error: "unauthorized" }, { status: 401 });
  }
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Europe/Berlin", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", hour12: false,
  }).formatToParts(new Date());
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  if (Number(get("hour")) !== 8 && req.nextUrl.searchParams.get("force") !== "1") {
    return NextResponse.json({ skipped: true, reason: `Berlin hour is ${get("hour")}, not 8` });
  }
  const today = `${get("year")}-${get("month")}-${get("day")}`;
  const origin = process.env.VERCEL_PROJECT_PRODUCTION_URL
    ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}`
    : req.nextUrl.origin;

  const results = await Promise.all(COUNTRIES.map((c) => check(origin, c, today)));
  const stale = results.filter((r) => !r.ok);
  let email = "not needed";
  if (stale.length) email = await sendEmail(stale, today, origin);

  // healthchecks.io: "the checker ran". If the page is stale and no email
  // could be sent, signal a failure there instead, so its own email goes out.
  const hc = process.env.HEALTHCHECK_URL;
  if (hc) {
    const failNow = stale.length > 0 && email !== "sent";
    try {
      await fetch(failNow ? `${hc.replace(/\/$/, "")}/fail` : hc, {
        method: "POST",
        body: stale.map((s) => `${s.country}: ${s.date ?? s.error ?? "no stories"}`).join("\n") || "all fresh",
      });
    } catch {
      /* the missing ping is itself the alarm */
    }
  }
  return NextResponse.json({ today, results, email }, { status: stale.length ? 500 : 200 });
}
