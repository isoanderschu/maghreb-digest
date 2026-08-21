"use client";

import { useState, type ReactNode } from "react";

/** Reveal a block of already-rendered rows behind a button.
 *
 *  Used for the outlet list: a story a dozen papers ran should not push its X
 *  commentary and the next story off the screen, but who else carried it is the
 *  single most useful thing about a cluster, so it collapses rather than
 *  truncates. The hidden rows are server-rendered and passed in as children, so
 *  this component owns only the open/closed state. */
export default function Collapse({
  children,
  count,
  label,
}: {
  children: ReactNode;
  count: number;
  label: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      {open && children}
      <button
        type="button"
        className="collapse-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {open ? "Show fewer" : label.replace("{n}", String(count))}
      </button>
    </>
  );
}
