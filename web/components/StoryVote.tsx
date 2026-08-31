"use client";

import { useEffect, useState } from "react";

const STORE = "digest-votes-v1";

/** Two quiet buttons under a story: was this worth the top of the page?
 *
 *  Deliberately not a rating scale. The only judgement that improves the
 *  ranking is the binary one the reader already makes when she looks at the
 *  page - "yes I wanted this" or "no, why is this here" - and anything finer
 *  costs more attention than it returns. Votes accumulate in localStorage and
 *  are sent in one batch from the /label page, so a vote never interrupts
 *  reading with a network call. */
export default function StoryVote({
  id,
  headline,
}: {
  id: string;
  headline: string;
}) {
  const [vote, setVote] = useState<string | null>(null);

  useEffect(() => {
    try {
      const all = JSON.parse(localStorage.getItem(STORE) || "{}");
      setVote(all[id]?.vote ?? null);
    } catch {
      /* ignore */
    }
  }, [id]);

  function cast(v: "up" | "down") {
    const next = vote === v ? null : v;
    setVote(next);
    try {
      const all = JSON.parse(localStorage.getItem(STORE) || "{}");
      if (next) all[id] = { vote: next, headline, at: new Date().toISOString() };
      else delete all[id];
      localStorage.setItem(STORE, JSON.stringify(all));
    } catch {
      /* private window - the vote is simply not kept */
    }
  }

  return (
    <div className="vote" aria-label="Was this worth showing?">
      <button
        className={`vote-btn${vote === "up" ? " vote-on" : ""}`}
        onClick={() => cast("up")}
        title="Worth showing"
      >
        ▲
      </button>
      <button
        className={`vote-btn${vote === "down" ? " vote-down" : ""}`}
        onClick={() => cast("down")}
        title="Should not be here"
      >
        ▼
      </button>
    </div>
  );
}
