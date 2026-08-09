"use client";

import { useState } from "react";

/** Story thumbnail.
 *
 *  Loads through our own /img proxy first, so the reader's browser does not
 *  announce her IP and reading habits to nine publishers on every page view.
 *
 *  If the proxy fails, it falls back to the publisher URL directly rather than
 *  showing nothing. That trade is deliberate: a proxy failure is invisible to us
 *  in production, and a page with no pictures is a worse outcome than a page
 *  where a few images were fetched directly. Only if BOTH fail does the image
 *  remove itself, because an empty grey rectangle holding open a column reads
 *  worse than no image at all.
 */
export default function Thumb({
  src,
  href,
  featured = false,
}: {
  src: string;
  href: string;
  featured?: boolean;
}) {
  const [stage, setStage] = useState<"proxy" | "direct" | "failed">("proxy");
  if (stage === "failed") return null;

  return (
    <a
      className="thumb-link"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      aria-hidden="true"
      tabIndex={-1}
    >
      <img
        className="thumb"
        src={stage === "proxy" ? `/img?u=${encodeURIComponent(src)}` : src}
        alt=""
        loading={featured ? "eager" : "lazy"}
        // Keep the direct fallback from leaking a referrer header to the
        // publisher; it still sees the IP, but not which page sent her.
        referrerPolicy="no-referrer"
        onError={() => setStage(stage === "proxy" ? "direct" : "failed")}
      />
    </a>
  );
}
