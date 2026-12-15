import { NextRequest, NextResponse } from "next/server";
import { cronAuthorized, dispatchWorkflow, unauthorized } from "@/lib/cron";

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
 *  Not earlier (the page is read later and should carry the night's news), and never starting at 07:00.
 *
 *  Configuration: CRON_SECRET and GITHUB_DISPATCH_TOKEN, see lib/cron.ts.
 */
export async function GET(req: NextRequest) {
  if (!cronAuthorized(req)) return unauthorized();
  const berlinHour = Number(
    new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/Berlin", hour: "2-digit", hour12: false })
      .format(new Date()),
  );
  if (berlinHour !== 6 && req.nextUrl.searchParams.get("force") !== "1") {
    return NextResponse.json({ skipped: true, reason: `Berlin hour is ${berlinHour}, not 6` });
  }
  return dispatchWorkflow("digest.yml");
}
