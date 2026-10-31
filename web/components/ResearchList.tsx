import SourceMark from "@/components/SourceMark";
import type { ResearchItem } from "@/lib/data";
import { daysAgo } from "@/lib/format";

/** The Research section: longer-form analysis on this country
 *  from the last 10 or 15 days (per country), newest first.
 *
 *  Listed on its own and never matched to the day's news stories (Tonio,
 *  2026-09-29): an analysis filed under a news item reads as a footnote to it.
 *  Jeune Afrique stays in French, as published. Al-Bayan's titles are in
 *  English, translated by the build, and its summaries in Arabic as published:
 *  `dir="auto"` lays out whichever script arrives. */
export default function ResearchList({
  items,
  country,
  digestDate,
  days,
}: {
  items: ResearchItem[];
  country: string;
  digestDate: string;
  days: number;
}) {
  const ref = new Date(`${digestDate}T00:00:00Z`);
  if (items.length === 0) {
    return (
      <p className="empty">
        No new analysis on {country} in the last {days} days.
      </p>
    );
  }
  return (
    <div className="research">
      {items.map((it) => (
        <a
          key={it.id}
          className="research-item"
          href={it.url}
          target="_blank"
          rel="noopener noreferrer"
        >
          <span className="research-meta">
            <SourceMark sourceName={it.source} size={17} />
            <span className="src-name">{it.source}</span>
            {it.type && (
              <>
                <span className="sep">·</span>
                <span className="research-type">{it.type}</span>
              </>
            )}
            <span className="sep">·</span>
            <time dateTime={it.published_at}>{daysAgo(it.published_at, ref)}</time>
          </span>
          <span className="research-title" dir="auto">{it.title}</span>
          {it.summary && <span className="research-summary" dir="auto">{it.summary}</span>}
        </a>
      ))}
    </div>
  );
}
