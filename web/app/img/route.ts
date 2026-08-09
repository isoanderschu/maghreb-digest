import { NextRequest } from "next/server";

/** Image proxy.
 *
 *  Story thumbnails come from nine different publishers. Hotlinking them means
 *  the reader's browser announces itself to every one of those outlets on every
 *  page view - IP address, and by implication which North African papers she
 *  reads and when. For a tool whose whole purpose is reading this press
 *  privately, that is the wrong default, and it is the same reasoning that made
 *  the outlet logos a build-time fetch rather than a hotlink.
 *
 *  Proxying also fixes publishers that refuse hotlinks outright (Le360's Arc
 *  resizer returns 403 to a bare request).
 *
 *  ALLOWED_HOSTS is what stops this being an open proxy. Without it, anyone
 *  could point the endpoint at arbitrary URLs and use our deployment to fetch
 *  and cache them.
 */
const ALLOWED_HOSTS = new Set([
  "f2.hespress.com",
  "fr.hespress.com",
  "www.hespress.com",
  "hespress.com",
  "telquel.ma",
  "aujourdhui.ma",
  "www.aujourdhui.ma",
  "www.yabiladi.com",
  "yabiladi.com",
  "fr.le360.ma",
  "le360.ma",
  "www.leconomiste.com",
  "leconomiste.com",
  "snrtnews.com",
  "www.medi1tv.com",
  "medi1tv.com",
]);

const MAX_BYTES = 4_000_000;

export async function GET(request: NextRequest) {
  const raw = request.nextUrl.searchParams.get("u");
  if (!raw) return new Response("missing u", { status: 400 });

  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    return new Response("bad url", { status: 400 });
  }
  if (url.protocol !== "https:" || !ALLOWED_HOSTS.has(url.hostname)) {
    return new Response("host not allowed", { status: 403 });
  }

  try {
    const upstream = await fetch(url, {
      headers: {
        // Some publishers serve images only to what looks like a browser, and
        // Le360's resizer wants a same-site referer.
        "User-Agent":
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 " +
          "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
        Referer: `${url.protocol}//${url.hostname}/`,
        Accept: "image/avif,image/webp,image/jpeg,image/png,*/*;q=0.8",
      },
      // Vercel caches this at the edge, so a given thumbnail is fetched once
      // per day rather than once per reader.
      next: { revalidate: 86_400 },
    });

    const type = upstream.headers.get("content-type") ?? "";
    if (!upstream.ok || !type.startsWith("image/")) {
      return new Response("upstream failed", { status: 502 });
    }
    const body = await upstream.arrayBuffer();
    if (body.byteLength > MAX_BYTES) {
      return new Response("too large", { status: 502 });
    }

    return new Response(body, {
      headers: {
        "Content-Type": type,
        "Cache-Control": "public, max-age=86400, s-maxage=604800, immutable",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return new Response("fetch error", { status: 502 });
  }
}
