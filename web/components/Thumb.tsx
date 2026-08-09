"use client";

import { useState } from "react";

/** Story thumbnail, routed through our own /img proxy.
 *
 *  Client component purely so a failed image can remove itself. A publisher
 *  pulling an image, or an occasional 502 from the proxy, previously left a
 *  grey rectangle holding open a 176px column — worse than no image at all.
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
  const [failed, setFailed] = useState(false);
  if (failed) return null;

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
        src={`/img?u=${encodeURIComponent(src)}`}
        alt=""
        loading={featured ? "eager" : "lazy"}
        onError={() => setFailed(true)}
      />
    </a>
  );
}
