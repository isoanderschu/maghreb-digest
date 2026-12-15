import { timingSafeEqual } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";

/** Shared by the routes under app/api/cron.
 *
 *  Configuration, as environment variables on the deployment:
 *    CRON_SECRET            Vercel sends it as "Authorization: Bearer ..." on
 *                           every cron call; anything else is refused, so a
 *                           stranger cannot trigger builds or emails.
 *    GITHUB_DISPATCH_TOKEN  fine-grained GitHub token, this repository only,
 *                           permission Actions: read and write.
 *    GITHUB_REPO            owner/name, defaults to this repository.
 */

/** True when the request carries the cron secret. Compared in constant time,
 *  so response timing says nothing about how much of a guess was right. */
export function cronAuthorized(req: NextRequest): boolean {
  const secret = process.env.CRON_SECRET;
  if (!secret) return false;
  const given = Buffer.from(req.headers.get("authorization") ?? "");
  const wanted = Buffer.from(`Bearer ${secret}`);
  return given.length === wanted.length && timingSafeEqual(given, wanted);
}

export function unauthorized(): NextResponse {
  return NextResponse.json({ error: "unauthorized" }, { status: 401 });
}

/** Ask GitHub to start a workflow on main now, and answer the cron call with
 *  the outcome. */
export async function dispatchWorkflow(
  workflow: string,
  inputs?: Record<string, string>,
): Promise<NextResponse> {
  const token = process.env.GITHUB_DISPATCH_TOKEN;
  if (!token) {
    return NextResponse.json({ error: "GITHUB_DISPATCH_TOKEN not set" }, { status: 503 });
  }
  const repo = process.env.GITHUB_REPO || "isoanderschu/maghreb-digest";
  const r = await fetch(
    `https://api.github.com/repos/${repo}/actions/workflows/${workflow}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(inputs ? { ref: "main", inputs } : { ref: "main" }),
    },
  );
  if (r.status !== 204) {
    const detail = (await r.text()).slice(0, 300);
    console.error(`${workflow} dispatch failed: HTTP ${r.status} ${detail}`);
    return NextResponse.json({ error: `GitHub answered ${r.status}`, detail }, { status: 502 });
  }
  return NextResponse.json({ dispatched: true, at: new Date().toISOString() });
}
