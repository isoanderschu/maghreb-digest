"use client";

import { useState } from "react";
import { lettermark } from "@/lib/format";

/** A round identity photo for an X account.
 *
 *  Round, not square, so it reads as a person against the square outlet logos.
 *  The image is a local file (pipeline/fetch_avatars.py), but Twitter rotates
 *  avatar URLs and a rebuild lags, so a missing file falls back to the same
 *  lettermark the outlets use rather than a broken-image glyph. */
export default function Avatar({
  src,
  name,
  size = 20,
}: {
  src?: string | null;
  name: string;
  size?: number;
}) {
  const [failed, setFailed] = useState(false);
  if (src && !failed) {
    return (
      <img
        className="mark mark-round"
        src={src}
        alt=""
        width={size}
        height={size}
        loading="lazy"
        onError={() => setFailed(true)}
      />
    );
  }
  const { text, hue } = lettermark(name);
  return (
    <span
      className="mark mark-letter mark-round"
      style={{
        width: size,
        height: size,
        fontSize: size * 0.46,
        background: `hsl(${hue} 42% 42%)`,
      }}
      aria-hidden="true"
    >
      {text}
    </span>
  );
}
