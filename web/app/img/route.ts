import { NextRequest } from "next/server";

/** Image proxy.
 *
 *  Story thumbnails come from about forty publishers. Hotlinking them means
 *  the reader's browser announces itself to every one of those outlets on every
 *  page view - IP address, and by implication which papers she reads and when.
 *  For a tool whose whole purpose is reading this press privately, that is the
 *  wrong default, and it is the same reasoning that made the outlet logos a
 *  build-time fetch rather than a hotlink.
 *
 *  Proxying also fixes publishers that refuse hotlinks outright (Le360's Arc
 *  resizer returns 403 to a bare request).
 *
 *  The allowlist is what stops this being an open proxy. Without it, anyone
 *  could point the endpoint at arbitrary URLs and use our deployment to fetch
 *  and cache them. It has to cover every configured publisher: an image whose
 *  host is missing fails the proxy and Thumb falls back to a DIRECT publisher
 *  load, which is exactly the leak the proxy exists to prevent, and nothing
 *  shows it. pipeline/check_image_hosts.py compares this list with the
 *  pipeline's source configs in CI.
 *
 *  It matches PUBLISHER DOMAINS and permits their subdomains, because images
 *  live on CDN subdomains (i1.hespress.com, media.shafaq.com) that cannot be
 *  enumerated in advance.
 */
const ALLOWED_DOMAINS = [
  // Algeria
  "algerie-eco.com",
  "aps.dz",
  "echoroukonline.com",
  "elkhabar.com",
  "elmoudjahid.dz",
  "elwatan.dz",
  "entv.dz",
  "horizons.dz",
  "lematindalgerie.com",
  "lequotidien-oran.dz",
  "radiom.info",
  "tsa-algerie.com",
  "twala.info",
  // Iraq
  "964media.com",
  "alsumaria.tv",
  "amwaj.media",
  "ina.iq",
  "rudaw.net",
  "shafaq.com",
  // Morocco
  "aujourdhui.ma",
  "hespress.com",
  "le360.ma",
  "leconomiste.com",
  "mapnews.ma",
  "medi1tv.com",
  "snrtnews.com",
  "telquel.ma",
  "yabiladi.com",
  // Tunisia
  "africanmanager.com",
  "attessia.tn",
  "businessnews.com.tn",
  "elhiwarettounsi.com",
  "inkyfada.com",
  "kapitalis.com",
  "lapresse.tn",
  "leaders.com.tn",
  "nawaat.org",
  "nessma.tv",
  "realites.com.tn",
  "tap.info.tn",
  "tunisiatv.tn",
];

/** WordPress's image CDN (Jetpack Photon) serves a publisher's images as
 *  https://i0.wp.com/<publisher host>/<path>. It will fetch from any site, so
 *  it is allowed only when the host in its path is itself allowed. */
const PHOTON = /^i[0-3]\.wp\.com$/;
const HOSTNAME = /^[a-z0-9.-]+$/i;

/** Exact domain, or a subdomain of it. The leading dot matters: without it
 *  "nothespress.com" would pass a naive endsWith check. */
function domainAllowed(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return ALLOWED_DOMAINS.some((d) => h === d || h.endsWith(`.${d}`));
}

function urlAllowed(url: URL): boolean {
  if (url.protocol !== "https:") return false;
  if (PHOTON.test(url.hostname)) {
    // The path segment is raw, still percent-encoded: "evil.com%23.hespress.com"
    // ends in ".hespress.com" but is not that host. Plain host names only.
    const origin = url.pathname.split("/")[1] ?? "";
    return HOSTNAME.test(origin) && domainAllowed(origin);
  }
  return domainAllowed(url.hostname);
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
  if (!urlAllowed(url)) {
    return new Response("host not allowed", { status: 403 });
  }

  try {
    const upstream = await fetchAllowed(url);
    if (upstream === null) {
      return new Response("redirect not allowed", { status: 502 });
    }

    const type = (upstream.headers.get("content-type") ?? "").toLowerCase();
    // SVG can carry scripts, and this route serves it from our own origin.
    if (!upstream.ok || !type.startsWith("image/") || type.startsWith("image/svg")) {
      return new Response("upstream failed", { status: 502 });
    }
    const body = await readCapped(upstream, MAX_BYTES);
    if (body === null) {
      return new Response("too large", { status: 502 });
    }

    return new Response(body, {
      headers: {
        "Content-Type": type,
        "Cache-Control": "public, max-age=86400, s-maxage=604800, immutable",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
      },
    });
  } catch {
    return new Response("fetch error", { status: 502 });
  }
}

/** Fetch, following at most three redirects by hand so that every hop is
 *  checked against the allowlist; an automatic redirect could lead the proxy
 *  to any host. Returns null when a redirect leaves the allowlist. */
async function fetchAllowed(start: URL): Promise<Response | null> {
  let url = start;
  for (let hop = 0; hop < 4; hop++) {
    const response = await fetch(url, {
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
      // the Cache-Control header GET sets, which the CDN honours.
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
      redirect: "manual",
    });
    const location = response.headers.get("location");
    if (response.status < 300 || response.status >= 400 || !location) return response;
    url = new URL(location, url);
    if (!urlAllowed(url)) return null;
  }
  return null;
}

/** The body, or null as soon as it passes `limit` bytes: a stated length is
 *  checked first, and a stream that runs on is cut off rather than held in
 *  memory whole. */
async function readCapped(response: Response, limit: number): Promise<Uint8Array | null> {
  if (Number(response.headers.get("content-length") ?? 0) > limit) return null;
  if (!response.body) return new Uint8Array();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.byteLength;
  }
  return out;
}
