import { NextRequest, NextResponse } from "next/server";

/** A read-only relay for one publisher's public WordPress API.
 *
 *  Horizons refuses connections from GitHub's runners but answers everyone
 *  else, so the morning build reads it through this route. Without it the
 *  build fell back to Google News, whose dates for Horizons are the day Google
 *  re-crawled a link: on 31/10, 70 of 75 articles were 2-30 days old and 12 of
 *  the top 14 stories were entirely old news (Tonio chose this route).
 *
 *  It relays nothing but the sites and API paths listed here, so it needs no
 *  secret: what it returns is already public. Five minutes at the CDN keeps a
 *  stray caller from reaching the publisher; the build's retries come later
 *  than that.
 *
 *    GET /api/wp-relay?site=horizons&path=posts&per_page=100&_fields=link
 */
const SITES: Record<string, string> = {
  horizons: "https://www.horizons.dz",
};
const PATHS = new Set(["posts", "categories"]);
const PARAMS = ["per_page", "page", "_fields"];

export const dynamic = "force-dynamic";
export const maxDuration = 30;
// Paris: the shortest way to Algiers, and not the US address range that
// Horizons refuses.
export const preferredRegion = "cdg1";

export async function GET(req: NextRequest) {
  const q = req.nextUrl.searchParams;
  const base = SITES[q.get("site") ?? ""];
  const path = q.get("path") ?? "";
  if (!base || !PATHS.has(path)) {
    return NextResponse.json({ error: "unknown site or path" }, { status: 400 });
  }
  const forward = new URLSearchParams();
  for (const name of PARAMS) {
    const value = q.get(name);
    if (value) forward.set(name, value);
  }
  try {
    const r = await fetch(`${base}/wp-json/wp/v2/${path}?${forward}`, {
      headers: { "User-Agent": "Mozilla/5.0 (compatible; digest-relay)" },
      cache: "no-store",
      signal: AbortSignal.timeout(25_000),
    });
    return new Response(await r.text(), {
      status: r.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": r.ok ? "public, s-maxage=300" : "no-store",
      },
    });
  } catch (exc) {
    const cause = exc instanceof Error ? (exc.cause as { code?: string } | undefined) : undefined;
    const reason = cause?.code ?? (exc instanceof Error ? exc.name : "fetch failed");
    console.error(`wp-relay ${base}: ${reason}`);
    return NextResponse.json({ error: reason }, { status: 502 });
  }
}
