"use client";

import { useState } from "react";

/** Overview / X / Research / All-headlines switcher for a country page.
 *
 *  The three views are all rendered server-side and toggled with CSS on a
 *  `data-view` attribute, rather than re-fetching or re-rendering. That keeps
 *  the page a static file — the digest is a frozen JSON snapshot and the site
 *  has no server at request time — and it means switching views is instant.
 *
 *  Children are passed through from the server component, so none of the digest
 *  data is serialised into the client bundle. */
const VIEWS = [
  { key: "overview", label: "Overview", hint: "The day's main stories, with commentary from X" },
  { key: "x", label: "X / Twitter", hint: "Every post from the followed accounts" },
  { key: "research", label: "Research", hint: "Analysis from Jeune Afrique, last 10 days" },
  { key: "headlines", label: "All headlines", hint: "All of today's stories, by topic" },
] as const;

export default function ViewTabs({
  children,
  research = true,
}: {
  children: React.ReactNode;
  /** False for a country without a research source: no Research tab. */
  research?: boolean;
}) {
  const [view, setView] = useState<string>("overview");

  return (
    <>
      <div className="viewtabs" role="tablist" aria-label="View">
        {VIEWS.filter((v) => research || v.key !== "research").map((v) => (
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
