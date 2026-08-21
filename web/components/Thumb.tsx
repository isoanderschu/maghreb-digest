"use client";

import { useState } from "react";
import { lettermark } from "@/lib/format";

/** Story thumbnail, with a guaranteed fallback so every story has a picture.
 *
 *  A real image loads through our own /img proxy first, so the reader's browser
 *  does not announce her IP and reading habits to publishers on every page view;
 *  if the proxy fails it tries the publisher URL directly (a page with pictures
 *  beats an invisible proxy failure). If there is no image at all - many stories
 *  come from Google-News feeds that carry none - or both loads fail, it shows a
 *  tinted card with the lead outlet's logo rather than a hole in the layout. */
export default function Thumb({
  src,
  href,
  featured = false,
  logo,
  name,
}: {
  src?: string | null;
  href: string;
  featured?: boolean;
  logo?: string | null;
  name: string;
}) {
  const [stage, setStage] = useState<"proxy" | "direct" | "fallback">(
    src ? "proxy" : "fallback",
  );

  const { text, hue } = lettermark(name);

  const inner =
    src && stage !== "fallback" ? (
      <img
        className="thumb"
        src={stage === "proxy" ? `/img?u=${encodeURIComponent(src)}` : src}
        alt=""
        loading={featured ? "eager" : "lazy"}
        referrerPolicy="no-referrer"
        onError={() => setStage(stage === "proxy" ? "direct" : "fallback")}
      />
    ) : (
      <div
        className="thumb thumb-fallback"
        style={{ ["--hue" as string]: String(hue) }}
      >
        {logo ? (
          <img className="thumb-fallback-logo" src={logo} alt="" loading="lazy" />
        ) : (
          <span
            className="thumb-fallback-mark"
            style={{ color: `hsl(${hue} 42% 42%)` }}
          >
            {text}
          </span>
        )}
      </div>
    );

  return (
    <a
      className="thumb-link"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      aria-hidden="true"
      tabIndex={-1}
    >
      {inner}
    </a>
  );
}
