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
 *  The allowlist is what stops this being an open proxy. Without it, anyone
 *  could point the endpoint at arbitrary URLs and use our deployment to fetch
 *  and cache them.
 *
 *  Covers all three countries' publishers. An earlier list held only the
 *  Moroccan domains, so every Tunisian and Algerian image failed the proxy and
 *  fell through to a DIRECT publisher load - exactly the IP leak the proxy
 *  exists to prevent, silently, for two thirds of the site.
 *
 *  It matches PUBLISHER DOMAINS and permits their subdomains, rather than
 *  enumerating hostnames. A first version listed exact hosts I guessed by hand
 *  and silently blocked i1.hespress.com - 39 of 74 images, the largest single
 *  source on the page - because images live on CDN subdomains (i1, f2, static)
 *  that no amount of guessing produces. The thumbnails just vanished, since
 *  Thumb removes itself on error.
 */
const ALLOWED_DOMAINS = [
  "aps.dz",
  "attessia.tn",
  "aujourdhui.ma",
  "businessnews.com.tn",
  "echoroukonline.com",
  "elhiwarettounsi.com",
  "elkhabar.com",
  "elwatan.dz",
  "hespress.com",
  "kapitalis.com",
  "lapresse.tn",
  "le360.ma",
  "leconomiste.com",
  "lequotidien-oran.dz",
  "mapnews.ma",
  "medi1tv.com",
  "nawaat.org",
  "nessma.tv",
  "radiom.info",
  "snrtnews.com",
  "tap.info.tn",
  "telquel.ma",
  "tsa-algerie.com",
  "watania.tn",
];

/** Exact domain, or a subdomain of it. The leading dot matters: without it
 *  "nothespress.com" would pass a naive endsWith check. */
function hostAllowed(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return ALLOWED_DOMAINS.some((d) => h === d || h.endsWith(`.${d}`));
}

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
  if (url.protocol !== "https:" || !hostAllowed(url.hostname)) {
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
      // Deliberately NOT using `next: { revalidate }`. Next's Data Cache is
      // meant for serialisable data, and routing multi-hundred-kilobyte binaries
      // through it is a production-only failure mode we cannot reproduce
      // locally. Edge caching is what actually matters here and it comes from
      // the Cache-Control header below, which the CDN honours.
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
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
