"use client";

import { useRef, useState, type ChangeEvent, type ClipboardEvent } from "react";

type Img = { name: string; dataUrl: string };

const MAX_IMAGES = 6;
const MAX_BYTES = 6_000_000; // per image, before base64

/** The feedback composer.
 *
 *  A plain textarea with two lightweight formatting helpers (bullet list, bold)
 *  that wrap the selection, plus screenshot support by paste OR file pick. On
 *  submit it POSTs to /api/feedback, which emails the maintainer. If email is
 *  not configured on the deployment the form falls back to a prefilled mailto,
 *  so a reader is never left with no way to send. */
export default function FeedbackForm({
  emailReady = false,
}: {
  /** True when the deployment has RESEND_API_KEY and can send directly. When
   *  false the form composes a mail in the reader's own client instead - which
   *  always works, needs no configuration, and is not an error state. */
  emailReady?: boolean;
}) {
  const [note, setNote] = useState("");
  const [images, setImages] = useState<Img[]>([]);
  const [status, setStatus] = useState<
    "idle" | "sending" | "sent" | "error" | "mailto"
  >("idle");
  const [error, setError] = useState("");
  const taRef = useRef<HTMLTextAreaElement>(null);

  function wrapSelection(before: string, after: string, linePrefix?: string) {
    const ta = taRef.current;
    if (!ta) return;
    const { selectionStart: s, selectionEnd: e, value } = ta;
    const sel = value.slice(s, e);
    let insert: string;
    if (linePrefix) {
      insert = (sel || "item")
        .split("\n")
        .map((l) => (l.trim() ? `${linePrefix}${l}` : l))
        .join("\n");
    } else {
      insert = `${before}${sel || "text"}${after}`;
    }
    const next = value.slice(0, s) + insert + value.slice(e);
    setNote(next);
    requestAnimationFrame(() => {
      ta.focus();
      ta.setSelectionRange(s, s + insert.length);
    });
  }

  function addFiles(files: FileList | File[]) {
    const list = Array.from(files).filter((f) => f.type.startsWith("image/"));
    for (const f of list) {
      if (f.size > MAX_BYTES) {
        setError(`"${f.name}" is over 6 MB and was skipped.`);
        continue;
      }
      const reader = new FileReader();
      reader.onload = () =>
        setImages((prev) =>
          prev.length >= MAX_IMAGES
            ? prev
            : [...prev, { name: f.name || "screenshot.png", dataUrl: String(reader.result) }],
        );
      reader.readAsDataURL(f);
    }
  }

  function onPaste(e: ClipboardEvent<HTMLTextAreaElement>) {
    const files = Array.from(e.clipboardData.files);
    if (files.length) {
      e.preventDefault();
      addFiles(files);
    }
  }

  function onPick(e: ChangeEvent<HTMLInputElement>) {
    if (e.target.files) addFiles(e.target.files);
    e.target.value = "";
  }

  const mailtoHref =
    `mailto:tonio.isenschmid@gmail.com?subject=${encodeURIComponent("Digest feedback")}` +
    `&body=${encodeURIComponent(note || "")}`;

  async function submit() {
    setError("");
    if (!note.trim() && images.length === 0) {
      setError("Add a note or a screenshot first.");
      return;
    }
    // No mail backend on this deployment: hand off to the reader's mail client
    // rather than firing a request we know will 503.
    if (!emailReady) {
      window.location.href = mailtoHref;
      return;
    }
    setStatus("sending");
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          note,
          page: typeof window !== "undefined" ? window.location.pathname : "",
          images: images.map((im) => ({
            filename: im.name,
            content: im.dataUrl.split(",")[1] || "",
          })),
        }),
      });
      if (res.ok) {
        setStatus("sent");
        setNote("");
        setImages([]);
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (data.error === "email_not_configured") {
        setStatus("mailto");
        return;
      }
      setStatus("error");
      setError(
        data.error === "too_large"
          ? "The screenshots are too large together. Remove one and retry."
          : "Could not send. Please try again in a moment.",
      );
    } catch {
      setStatus("error");
      setError("Could not send. Check your connection and retry.");
    }
  }

  if (status === "sent") {
    return (
      <div className="fb-done">
        <p>Thank you — your feedback was sent.</p>
        <button className="fb-btn" onClick={() => setStatus("idle")}>
          Send another
        </button>
      </div>
    );
  }

  return (
    <div className="fb">
      <div className="fb-tools">
        <button
          type="button"
          className="fb-tool"
          onClick={() => wrapSelection("", "", "- ")}
          title="Bullet list"
        >
          • List
        </button>
        <button
          type="button"
          className="fb-tool"
          onClick={() => wrapSelection("**", "**")}
          title="Bold"
        >
          <strong>B</strong>old
        </button>
        <span className="fb-hint">
          Start a line with <code>-</code> for a bullet; wrap text in{" "}
          <code>**</code> for bold.
        </span>
      </div>

      <textarea
        ref={taRef}
        className="fb-text"
        value={note}
        onChange={(e) => setNote(e.target.value)}
        onPaste={onPaste}
        rows={9}
        placeholder="What is working, what is broken, what would help… You can paste a screenshot straight in."
      />

      {images.length > 0 && (
        <div className="fb-thumbs">
          {images.map((im, i) => (
            <div key={i} className="fb-thumb">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={im.dataUrl} alt={im.name} />
              <button
                type="button"
                className="fb-remove"
                onClick={() => setImages((p) => p.filter((_, j) => j !== i))}
                aria-label={`Remove ${im.name}`}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="fb-actions">
        <label className="fb-btn fb-btn-ghost">
          Add screenshot
          <input
            type="file"
            accept="image/*"
            multiple
            onChange={onPick}
            hidden
          />
        </label>
        <button
          type="button"
          className="fb-btn"
          onClick={submit}
          disabled={status === "sending"}
        >
          {status === "sending"
            ? "Sending…"
            : emailReady
              ? "Send feedback"
              : "Open in email app"}
        </button>
      </div>

      {error && <p className="fb-error">{error}</p>}

      {!emailReady && (
        <p className="fb-hint">
          This opens a pre-filled mail in your own email app. Screenshots stay
          in the box above — attach them in your mail client, or ask the
          maintainer to switch on direct sending.
        </p>
      )}

      {status === "mailto" && (
        <p className="fb-error">
          Email isn’t wired up on this deployment yet.{" "}
          <a href={mailtoHref}>Send it by email instead</a> (screenshots won’t
          attach automatically that way — add them in your mail app).
        </p>
      )}
    </div>
  );
}
