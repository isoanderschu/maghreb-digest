import { NextRequest, NextResponse } from "next/server";

/** Saturday trigger for the weekly report email (.github/workflows/weekly-report.yml).
 *
 *  Same reason as api/cron/digest: GitHub's own schedule fires 6-8 hours late
 *  on this repository, so on 10/10 the report had not arrived by lunchtime.
 *  Vercel Cron calls this route and it asks GitHub to start the workflow now.
 *
 *  WHEN: Saturday 08:xx Berlin, all year. Vercel Cron runs in UTC with hour
 *  precision on Hobby, so two jobs are scheduled (Saturdays 06:00 and 07:00
 *  UTC) and only the one in Berlin's 08:00 hour dispatches. The workflow is
 *  started with trigger=cron, so it skips if the week's report was already
 *  sent - GitHub's late schedule then skips too.
 *
 *  Configuration: CRON_SECRET and GITHUB_DISPATCH_TOKEN, as for api/cron/digest.
 */
const REPO = process.env.GITHUB_REPO || "isoanderschu/maghreb-digest";
const WORKFLOW = "weekly-report.yml";

export async function GET(req: NextRequest) {
  const secret = process.env.CRON_SECRET;
  if (!secret || req.headers.get("authorization") !== `Bearer ${secret}`) {
    return NextResponse.json({ error: "unauthorized" }, { status: 401 });
  }
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/Berlin", weekday: "short", hour: "2-digit", hour12: false,
  }).formatToParts(new Date());
  const hour = Number(parts.find((p) => p.type === "hour")?.value);
  const weekday = parts.find((p) => p.type === "weekday")?.value;
  if ((hour !== 8 || weekday !== "Sat") && req.nextUrl.searchParams.get("force") !== "1") {
    return NextResponse.json({ skipped: true, reason: `Berlin time is ${weekday} ${hour}h, not Sat 8h` });
  }
  const token = process.env.GITHUB_DISPATCH_TOKEN;
  if (!token) {
    return NextResponse.json({ error: "GITHUB_DISPATCH_TOKEN not set" }, { status: 503 });
  }
  const r = await fetch(
    `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: "main", inputs: { send: "true", trigger: "cron" } }),
    },
  );
  if (r.status !== 204) {
    const detail = (await r.text()).slice(0, 300);
    console.error(`weekly report dispatch failed: HTTP ${r.status} ${detail}`);
    return NextResponse.json({ error: `GitHub answered ${r.status}`, detail }, { status: 502 });
  }
  return NextResponse.json({ dispatched: true, at: new Date().toISOString() });
}
