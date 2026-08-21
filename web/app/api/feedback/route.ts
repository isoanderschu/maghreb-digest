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

type Attachment = { filename: string; content: string };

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
  const key = process.env.RESEND_API_KEY;
  if (!key) {
    return NextResponse.json(
      { error: "email_not_configured" },
      { status: 503 },
    );
  }

  let body: { note?: string; page?: string; images?: Attachment[] };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "bad_request" }, { status: 400 });
  }

  const note = (body.note || "").trim();
  const images = Array.isArray(body.images) ? body.images.slice(0, 6) : [];
  if (!note && images.length === 0) {
    return NextResponse.json({ error: "empty" }, { status: 400 });
  }

  const total = images.reduce((n, a) => n + (a.content?.length || 0), 0);
  if (total > MAX_TOTAL_BYTES) {
    return NextResponse.json({ error: "too_large" }, { status: 413 });
  }

  const where = body.page ? ` (from ${body.page})` : "";
  const html =
    `<div style="font-family:system-ui,sans-serif;font-size:15px;line-height:1.5">` +
    `<p style="color:#666;font-size:12px">Digest feedback${escapeHtml(where)}</p>` +
    (note ? noteToHtml(note) : "<p><em>(no text, screenshot only)</em></p>") +
    (images.length
      ? `<p style="color:#666;font-size:12px">${images.length} screenshot(s) attached</p>`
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
        attachments: images.map((a, i) => ({
          filename: a.filename || `screenshot-${i + 1}.png`,
          content: a.content,
        })),
      }),
      signal: AbortSignal.timeout(15000),
    });
    if (!res.ok) {
      const detail = await res.text();
      return NextResponse.json(
        { error: "send_failed", detail: detail.slice(0, 200) },
        { status: 502 },
      );
    }
    return NextResponse.json({ ok: true });
  } catch {
    return NextResponse.json({ error: "send_failed" }, { status: 502 });
  }
}
