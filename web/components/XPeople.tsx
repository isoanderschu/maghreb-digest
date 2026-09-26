import VoiceRow from "@/components/VoiceRow";
import type { XPerson } from "@/lib/data";
import { dayLabel } from "@/lib/format";

/** Posts grouped by person, for the X section.
 *
 *  Every post is shown — no caps, no "+N more on X" (Tonio, 2026-09-26: she
 *  should never have to switch to X). Grouping by person, with a name list and
 *  counts on top, keeps the most prolific account from burying the quiet ones
 *  without hiding anything. People are ordered by their most recent post;
 *  within a person, newest first under real date headings. */
export default function XPeople({
  people,
  anchor,
  showStory,
}: {
  people: XPerson[];
  /** Prefix for in-page anchors, unique per rendering on the page. */
  anchor: string;
  /** Show which story each post was attached to (X view only). */
  showStory: boolean;
}) {
  if (people.length === 0) return null;
  return (
    <>
      <nav className="xnav" aria-label="People">
        {people.map((person) => (
          <a key={person.handle} className="allbtn" href={`#${anchor}-${person.handle}`}>
            {person.name}
            <span className="count-box">{person.rows.length}</span>
          </a>
        ))}
      </nav>

      {people.map((person) => {
        let lastDay = "";
        return (
          <section
            className="xperson"
            key={person.handle}
            id={`${anchor}-${person.handle}`}
          >
            <h3 className="xperson-head">
              {person.name}
              <span className="xperson-n">
                {person.rows.length} {person.rows.length === 1 ? "post" : "posts"}
              </span>
            </h3>
            {person.rows.map(({ post, story }) => {
              const day = dayLabel(post.published_at);
              const heading = day !== lastDay;
              lastDay = day;
              return (
                <div key={post.id}>
                  {heading && <div className="xday">{day}</div>}
                  <VoiceRow post={post} story={showStory ? story : null} />
                </div>
              );
            })}
          </section>
        );
      })}
    </>
  );
}
