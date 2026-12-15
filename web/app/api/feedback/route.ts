import { NextRequest, NextResponse } from "next/server";

/** Feedback inbox.
 *
 *  The feedback page POSTs a note (plus optional screenshots) here and this
 *  route emails it to the maintainer. Email goes out through Resend, called
 *  over plain fetch so there is no SDK dependency to carry.
 *
 *  Configuration, both as environment variables on the deployment:
 *    RESEND_API_KEY   required - without it the route returns 503 and the form
 *                     tells the reader to use the mailto fallback instead.
 *    FEEDBACK_TO      destination; defaults to the maintainer's address.
 *    FEEDBACK_FROM    sender; defaults to Resend's shared onboarding@resend.dev,
 *                     which delivers only to the Resend account owner - exactly
 *                     the single-recipient case here, so it needs no verified
 *                     domain to start.
 */
const TO = process.env.FEEDBACK_TO || "tonio.isenschmid@gmail.com";
const FROM = process.env.FEEDBACK_FROM || "Digest feedback <onboarding@resend.dev>";
const MAX_TOTAL_BYTES = 8_000_000;
const MAX_NOTE_CHARS = 20_000;

/** Generous sliding-window rate limits (per warm serverless instance).
 *  High enough that a real reader never hits them, low enough to stop automated
 *  spam bursts from draining Resend quota. Override with env vars if needed. */
const PER_IP_WINDOW_MS = 60 * 60 * 1000; // 1 hour
const PER_IP_LIMIT = Number(process.env.FEEDBACK_RATE_LIMIT_PER_HOUR) || 30;
const GLOBAL_WINDOW_MS = 24 * 60 * 60 * 1000; // 24 hours
const GLOBAL_LIMIT = Number(process.env.FEEDBACK_RATE_LIMIT_PER_DAY) || 100;
const MAX_TRACKED_IPS = 1000;

const ipHits = new Map<string, number[]>();
let globalHits: number[] = [];

function clientIp(request: NextRequest): string {
  // Prefer Vercel's own header (cannot be spoofed by the caller on Vercel).
  const vercelIp = request.headers.get("x-vercel-forwarded-for");
  if (vercelIp) return vercelIp.split(",")[0].trim();
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) return forwarded.split(",")[0].trim();
  return request.headers.get("x-real-ip")?.trim() || "unknown";
}

function checkRateLimit(ip: string, now = Date.now()): { ok: true } | { ok: false; retryAfterSec: number } {
  const globalCutoff = now - GLOBAL_WINDOW_MS;
  globalHits = globalHits.filter((t) => t > globalCutoff);
  if (globalHits.length >= GLOBAL_LIMIT) {
    const retryAfterSec = Math.max(1, Math.ceil((globalHits[0] + GLOBAL_WINDOW_MS - now) / 1000));
    return { ok: false, retryAfterSec };
  }

  const ipCutoff = now - PER_IP_WINDOW_MS;
  if (ipHits.size >= MAX_TRACKED_IPS && !ipHits.has(ip)) {
    for (const [k, hits] of ipHits) {
      const fresh = hits.filter((t) => t > ipCutoff);
      if (fresh.length === 0) ipHits.delete(k);
      else ipHits.set(k, fresh);
    }
    if (ipHits.size >= MAX_TRACKED_IPS) {
      const oldestKey = ipHits.keys().next().value;
      if (oldestKey !== undefined) ipHits.delete(oldestKey);
    }
  }

  const hits = (ipHits.get(ip) || []).filter((t) => t > ipCutoff);
  if (hits.length >= PER_IP_LIMIT) {
    ipHits.set(ip, hits);
    const retryAfterSec = Math.max(1, Math.ceil((hits[0] + PER_IP_WINDOW_MS - now) / 1000));
    return { ok: false, retryAfterSec };
  }

  hits.push(now);
  ipHits.set(ip, hits);
  globalHits.push(now);
  return { ok: true };
}

function isSameOrigin(request: NextRequest): boolean {
  const origin = request.headers.get("origin");
  if (!origin) return true;
  const host = request.headers.get("x-forwarded-host") || request.headers.get("host");
  if (!host) return true;
  try {
    return new URL(origin).host === host;
  } catch {
    return false;
  }
}

type Attachment = { filename: string; content: string };

/** The form only sends pictures, but the route is public, so anything else
 *  posted here would arrive in the maintainer's inbox as a file attachment
 *  under a trusted subject line. Each attachment is identified by its first
 *  bytes, not by its name; anything that is not a known image format is
 *  dropped, and the file name gets the extension of the detected format. */
function imageExtension(base64: string): string | null {
  const head = Buffer.from(base64.slice(0, 24), "base64");
  const ascii = head.toString("latin1");
  if (head[0] === 0x89 && ascii.slice(1, 4) === "PNG") return "png";
  if (head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff) return "jpg";
  if (ascii.startsWith("GIF8")) return "gif";
  if (ascii.startsWith("RIFF") && ascii.slice(8, 12) === "WEBP") return "webp";
  if (ascii.slice(4, 8) === "ftyp") {
    const brand = ascii.slice(8, 12);
    if (brand === "avif" || brand === "avis") return "avif";
    if (["heic", "heix", "hevc", "mif1", "msf1"].includes(brand)) return "heic";
  }
  return null;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/** Render the plain-text note as simple HTML: "- " lines become a bullet list,
 *  **bold** becomes bold, blank lines break paragraphs. Deliberately tiny - the
 *  point is a readable email, not a markdown engine. */
function noteToHtml(note: string): string {
  const lines = note.split(/\r?\n/);
  const out: string[] = [];
  let inList = false;
  const inline = (t: string) =>
    escapeHtml(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  for (const line of lines) {
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    if (bullet) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${inline(bullet[1])}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(line.trim() ? `<p>${inline(line)}</p>` : "");
    }
  }
  if (inList) out.push("</ul>");
  return out.join("\n");
}

export async function POST(request: NextRequest) {
  if (!isSameOrigin(request)) {
    return NextResponse.json({ error: "forbidden" }, { status: 403 });
  }

  const key = process.env.RESEND_API_KEY;
  if (!key) {
    return NextResponse.json(
      { error: "email_not_configured" },
      { status: 503 },
    );
  }

  const limit = checkRateLimit(clientIp(request));
  if (!limit.ok) {
    return NextResponse.json(
      { error: "rate_limited" },
      {
        status: 429,
        headers: { "Retry-After": String(limit.retryAfterSec) },
      },
    );
  }

  let body: { note?: string; page?: string; images?: Attachment[] };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "bad_request" }, { status: 400 });
  }

  const note = (typeof body.note === "string" ? body.note : "").trim().slice(0, MAX_NOTE_CHARS);
  const sent = Array.isArray(body.images) ? body.images.slice(0, 6) : [];
  const images = sent.flatMap((a, i) => {
    const content = typeof a?.content === "string" ? a.content : "";
    const ext = imageExtension(content);
    if (!ext) return [];
    const stem =
      (typeof a?.filename === "string"
        ? a.filename.replace(/\.[^.]*$/, "").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 80)
        : "") || `screenshot-${i + 1}`;
    return [{ filename: `${stem}.${ext}`, content }];
  });
  const dropped = sent.length - images.length;
  if (!note && images.length === 0) {
    return NextResponse.json({ error: "empty" }, { status: 400 });
  }

  const total = images.reduce((n, a) => n + a.content.length, 0);
  if (total > MAX_TOTAL_BYTES) {
    return NextResponse.json({ error: "too_large" }, { status: 413 });
  }

  const safePage =
    typeof body.page === "string"
      ? body.page.replace(/[\r\n\t]+/g, " ").trim().slice(0, 120)
      : "";
  const where = safePage ? ` (from ${safePage})` : "";
  const html =
    `<div style="font-family:system-ui,sans-serif;font-size:15px;line-height:1.5">` +
    `<p style="color:#666;font-size:12px">Digest feedback${escapeHtml(where)}</p>` +
    (note ? noteToHtml(note) : "<p><em>(no text, screenshot only)</em></p>") +
    (images.length
      ? `<p style="color:#666;font-size:12px">${images.length} screenshot(s) attached</p>`
      : "") +
    (dropped
      ? `<p style="color:#666;font-size:12px">${dropped} attachment(s) dropped: not an image</p>`
      : "") +
    `</div>`;

  try {
    const res = await fetch("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${key}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from: FROM,
        to: [TO],
        subject: `Digest feedback${where}`,
        html,
        text: note || "(screenshot only)",
        attachments: images,
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) {
      // Resend's error text stays in the server log, not in the public response.
      console.error(`feedback send failed: HTTP ${res.status} ${(await res.text()).slice(0, 300)}`);
      return NextResponse.json({ error: "send_failed" }, { status: 502 });
    }
    return NextResponse.json({ ok: true });
  } catch {
    return NextResponse.json({ error: "send_failed" }, { status: 502 });
  }
}
