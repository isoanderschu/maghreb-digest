import { NextRequest, NextResponse } from "next/server";

/** Morning trigger for the digest build.
 *
 *  GitHub's own schedule (`cron` in .github/workflows/digest.yml) fires hours
 *  late: every scheduled run since mid-September started 5-6 hours after
 *  03:30 UTC, while a run requested through the API starts within seconds. So
 *  Vercel Cron (vercel.json) calls this route early in the morning and it asks
 *  GitHub to start the workflow now. The build itself still runs on GitHub;
 *  this route only presses the button.
 *
 *  WHEN: 06:00 Berlin time, all year. Vercel Cron schedules in UTC, and on the
 *  Hobby plan a daily job fires somewhere within its hour. So two jobs are
 *  scheduled (04:00 and 05:00 UTC) and only the one that lands in the 06:00
 *  hour in Berlin dispatches: 04:xx UTC in summer (CEST), 05:xx in winter.
 *  Tonio's call: not earlier (his mother reads later and should get the
 *  night's news), and never starting at 07:00.
 *
 *  Configuration, as environment variables on the deployment:
 *    CRON_SECRET            Vercel sends it as "Authorization: Bearer ..." on
 *                           every cron call; anything else is refused, so a
 *                           stranger cannot trigger builds.
 *    GITHUB_DISPATCH_TOKEN  fine-grained GitHub token, this repository only,
 *                           permission Actions: read and write.
 */
const REPO = process.env.GITHUB_REPO || "isoanderschu/maghreb-digest";
const WORKFLOW = "digest.yml";

export async function GET(req: NextRequest) {
  const secret = process.env.CRON_SECRET;
  if (!secret || req.headers.get("authorization") !== `Bearer ${secret}`) {
    return NextResponse.json({ error: "unauthorized" }, { status: 401 });
  }
  const berlinHour = Number(
    new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/Berlin", hour: "2-digit", hour12: false })
      .format(new Date()),
  );
  if (berlinHour !== 6 && req.nextUrl.searchParams.get("force") !== "1") {
    return NextResponse.json({ skipped: true, reason: `Berlin hour is ${berlinHour}, not 6` });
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
      body: JSON.stringify({ ref: "main" }),
    },
  );
  if (r.status !== 204) {
    const detail = (await r.text()).slice(0, 300);
    console.error(`digest dispatch failed: HTTP ${r.status} ${detail}`);
    return NextResponse.json({ error: `GitHub answered ${r.status}`, detail }, { status: 502 });
  }
  return NextResponse.json({ dispatched: true, at: new Date().toISOString() });
}
