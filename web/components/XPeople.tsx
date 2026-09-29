"use client";

import { useState } from "react";
import VoiceRow from "@/components/VoiceRow";
// Type-only, so data.ts's node:fs never reaches the client bundle.
import type { XPerson } from "@/lib/data";
import { dayLabel } from "@/lib/format";

/** How many posts each person shows before "Show every post by …", when more
 *  than one person is on screen. With a single person, everything shows. */
const PER_PERSON = 5;

/** Posts grouped by person, for the X section.
 *
 *  Nothing is dropped - every relevant post is in the data, so she never has
 *  to go to X (Tonio, 2026-09-26). The name buttons FILTER: each click adds or
 *  removes that person, so she can pick one, two or any number; "All" clears
 *  the selection. With several people on screen each shows its
 *  latest five, with a button for the rest; with one person (only one posted,
 *  or she filtered to one) all of that person's posts show. People are ordered
 *  by their most recent post; within a person, newest first under dates. */
export default function XPeople({
  people,
  showStory,
  timeZone,
}: {
  people: XPerson[];
  /** The country's zone, for the date headings (lib/format TIME_ZONES). */
  timeZone?: string;
  /** Show which story each post was attached to (X view only). */
  showStory: boolean;
}) {
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [opened, setOpened] = useState<Set<string>>(new Set());

  if (people.length === 0) return null;
  const visible = picked.size > 0 ? people.filter((p) => picked.has(p.handle)) : people;
  const toggle = (handle: string) => {
    const next = new Set(picked);
    if (next.has(handle)) next.delete(handle);
    else next.add(handle);
    setPicked(next);
  };
  const single = visible.length === 1;
  const total = people.reduce((n, p) => n + p.rows.length, 0);
  const expand = (handle: string) => setOpened(new Set(opened).add(handle));
  /** Back to the latest five. Collapsing a long list from its bottom leaves the
   *  reader deep inside whoever comes next, so if this person's section now
   *  starts above the screen, bring its name back into view. */
  const collapse = (handle: string, button: HTMLElement) => {
    const next = new Set(opened);
    next.delete(handle);
    setOpened(next);
    const section = button.closest("section");
    requestAnimationFrame(() => {
      if (section && section.getBoundingClientRect().top < 0) {
        section.scrollIntoView({ block: "start" });
      }
    });
  };

  return (
    <>
      {people.length > 1 && (
        <nav className="xnav" aria-label="Filter by person">
          <button
            type="button"
            className={picked.size === 0 ? "allbtn allbtn-on" : "allbtn"}
            aria-pressed={picked.size === 0}
            onClick={() => setPicked(new Set())}
          >
            All
            <span className="count-box">{total}</span>
          </button>
          {people.map((person) => (
            <button
              type="button"
              key={person.handle}
              className={picked.has(person.handle) ? "allbtn allbtn-on" : "allbtn"}
              aria-pressed={picked.has(person.handle)}
              onClick={() => toggle(person.handle)}
            >
              {person.name}
              <span className="count-box">{person.rows.length}</span>
            </button>
          ))}
        </nav>
      )}

      {visible.map((person) => {
        const expanded = opened.has(person.handle);
        const all = single || expanded;
        const rows = all ? person.rows : person.rows.slice(0, PER_PERSON);
        const rest = person.rows.length - PER_PERSON;
        let lastDay = "";
        return (
          <section className="xperson" key={person.handle}>
            <h3 className="xperson-head">
              {person.name}
              <span className="xperson-n">
                {person.rows.length} {person.rows.length === 1 ? "post" : "posts"}
              </span>
            </h3>
            {rows.map(({ post, story }) => {
              const day = dayLabel(post.published_at, timeZone);
              const heading = day !== lastDay;
              lastDay = day;
              return (
                <div key={post.id}>
                  {heading && <div className="xday">{day}</div>}
                  <VoiceRow post={post} story={showStory ? story : null} />
                </div>
              );
            })}
            {/* A toggle, not a one-way door: with a prolific account (19 more
                for one Iraq commentator) the expanded list swamps the page. */}
            {!single && rest > 0 && (
              <button
                type="button"
                className="xmore"
                aria-expanded={expanded}
                onClick={(e) =>
                  expanded ? collapse(person.handle, e.currentTarget) : expand(person.handle)
                }
              >
                {expanded
                  ? `Show only the latest ${PER_PERSON}`
                  : `Show every post by ${person.name} (${rest} more)`}
              </button>
            )}
          </section>
        );
      })}
    </>
  );
}
