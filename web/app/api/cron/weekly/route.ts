import { NextRequest, NextResponse } from "next/server";
import { cronAuthorized, dispatchWorkflow, unauthorized } from "@/lib/cron";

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
 *  Configuration: CRON_SECRET and GITHUB_DISPATCH_TOKEN, see lib/cron.ts.
 */
export async function GET(req: NextRequest) {
  if (!cronAuthorized(req)) return unauthorized();
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/Berlin", weekday: "short", hour: "2-digit", hour12: false,
  }).formatToParts(new Date());
  const hour = Number(parts.find((p) => p.type === "hour")?.value);
  const weekday = parts.find((p) => p.type === "weekday")?.value;
  if ((hour !== 8 || weekday !== "Sat") && req.nextUrl.searchParams.get("force") !== "1") {
    return NextResponse.json({ skipped: true, reason: `Berlin time is ${weekday} ${hour}h, not Sat 8h` });
  }
  return dispatchWorkflow("weekly-report.yml", { send: "true", trigger: "cron" });
}
