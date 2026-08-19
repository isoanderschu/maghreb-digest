"use client";

import { useState } from "react";

/** Standard / News / X switcher for a country page.
 *
 *  The three views are all rendered server-side and toggled with CSS on a
 *  `data-view` attribute, rather than re-fetching or re-rendering. That keeps
 *  the page a static file — the digest is a frozen JSON snapshot and the site
 *  has no server at request time — and it means switching views is instant.
 *
 *  Children are passed through from the server component, so none of the digest
 *  data is serialised into the client bundle. */
const VIEWS = [
  { key: "standard", label: "Standard", hint: "News, with X commentary in place" },
  { key: "news", label: "News", hint: "Articles only" },
  { key: "x", label: "X / Twitter", hint: "Posts only" },
] as const;

export default function ViewTabs({ children }: { children: React.ReactNode }) {
  const [view, setView] = useState<string>("standard");

  return (
    <>
      <div className="viewtabs" role="tablist" aria-label="View">
        {VIEWS.map((v) => (
          <button
            key={v.key}
            type="button"
            role="tab"
            aria-selected={view === v.key}
            title={v.hint}
            className={view === v.key ? "vt vt-on" : "vt"}
            onClick={() => setView(v.key)}
          >
            {v.label}
          </button>
        ))}
      </div>
      <div className="viewroot" data-view={view}>
        {children}
      </div>
    </>
  );
}
