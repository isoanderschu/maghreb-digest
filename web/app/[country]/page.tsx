import { notFound } from "next/navigation";
import HeadlineRow from "@/components/HeadlineRow";
import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import VoiceRow from "@/components/VoiceRow";
import {
  availableCountries,
  getDigest,
  groupedHeadlines,
  rankedStories,
} from "@/lib/data";

export function generateStaticParams() {
  return availableCountries().map((country) => ({ country }));
}

export default async function CountryPage({
  params,
}: {
  params: Promise<{ country: string }>;
}) {
  const { country } = await params;
  const digest = getDigest(country);
  if (!digest) notFound();

  const available = availableCountries();
  const ranked = rankedStories(digest, 14);
  const rankedIds = new Set(ranked.map((s) => s.id));

  // Everything ingested today, grouped by topic — the completeness backstop
  // that makes aggressive ranking safe. One row per story, not per article.
  const { groups, offBeat } = groupedHeadlines(digest);
  const inScope = groups.reduce((n, g) => n + g.stories.length, 0);

  const failed = digest.source_health.filter((s) => s.count === 0);

  return (
    <Shell
      title={digest.display_name}
      meta={`${digest.digest_date} · last ${digest.window_hours}h · ${digest.stats.articles} articles from ${digest.source_health.length} sources · ${digest.stats.stories} stories`}
      current={country}
      available={available}
    >
      <div className="section-head">
        <h2>{digest.display_name} news overview</h2>
        <span className="note">
ordered by how many outlets carried it
        </span>
      </div>

      {ranked.length === 0 ? (
        <p className="empty">No stories passed the filters for this window.</p>
      ) : (
        ranked.map((story, i) => (
          <StoryBlock
            key={story.id}
            story={story}
            digestDate={digest.digest_date}
            featured={i === 0}
          />
        ))
      )}

      {(digest.voices ?? []).length > 0 && (
        <>
          <div className="section-head">
            <h2>X / Twitter</h2>
            <span className="note">
              posts matching no story in today&rsquo;s digest
            </span>
          </div>
          {/* Deliberately worded as an observation about our own coverage, not
              an inference about theirs. We cannot tell a suppressed story from
              one that is four hours early, or from a gap in our source list. */}
          <p className="section-note">
            That these match nothing above means the outlets we track have not
            carried them — not that anything was suppressed.
          </p>
          <div className="voices voices-loose">
            {(digest.voices ?? []).map((p) => (
              <VoiceRow key={p.id} post={p} />
            ))}
          </div>
        </>
      )}

      <div className="section-head">
        <h2>All headlines</h2>
        <span className="note">
          {inScope} stories by topic
          {offBeat.length > 0 && ` · ${offBeat.length} off-beat`}
        </span>
      </div>

      <details className="sweep">
        <summary>
          Show everything ingested today, grouped by topic — including stories
          the ranking pushed down
        </summary>
        <div>
          {/* Collapsed by default: the count alone answers "was there anything
              in the economy today", and opening a section is one click. */}
          {groups.map((group) => (
            <details className="tgroup" key={group.key}>
              <summary>
                {group.label}
                <span className="tgroup-n">{group.stories.length}</span>
              </summary>
              <div>
                {group.stories.map((story) => (
                  <HeadlineRow
                    key={story.id}
                    story={story}
                    ranked={rankedIds.has(story.id)}
                  />
                ))}
              </div>
            </details>
          ))}

          {/* Off-beat is collapsed rather than dropped: the whole point of this
              view is that nothing disappears, including our own mistakes. */}
          {offBeat.length > 0 && (
            <details className="tgroup tgroup-off">
              <summary>
                Judged off-beat
                <span className="tgroup-n">{offBeat.length}</span>
              </summary>
              <div>
                {offBeat.map((story) => (
                  <HeadlineRow key={story.id} story={story} />
                ))}
              </div>
            </details>
          )}
        </div>
      </details>

      <div className="health">
        <strong>What was filtered.</strong>{" "}
        {digest.stats.dropped_junk ?? 0} items dropped as non-articles
        {digest.junk_dropped && Object.keys(digest.junk_dropped).length > 0 && (
          <>
            {" ("}
            {Object.entries(digest.junk_dropped)
              .map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`)
              .join(", ")}
            {")"}
          </>
        )}
        {(digest.stats.dropped_gate0 ?? 0) > 0 &&
          `, ${digest.stats.dropped_gate0} on URL section`}
        {(digest.stats.corroboration_only ?? 0) > 0 && (
          <>
            {`, ${digest.stats.corroboration_only} kept out of the ranked view as `}
            corroboration-only sources (Google-News-only outlets, which carry no
            section metadata to filter sport or foreign copy)
          </>
        )}
        .
        <div style={{ marginTop: 6 }}>
          <strong>Source health.</strong>{" "}
        {digest.source_health
          .map((s) => `${s.name} ${s.count}`)
          .join(" · ")}
        </div>
        {failed.length > 0 && (
          <div className="bad" style={{ marginTop: 6 }}>
            Returned nothing this run: {failed.map((s) => s.name).join(", ")}
          </div>
        )}
        {digest.stats.labelled === 0 && (
          <div style={{ marginTop: 6 }}>
            English headlines and summaries are off — no{" "}
            <code>ANTHROPIC_API_KEY</code> was set when this digest was built, so
            stories fall back to their lead headline.
          </div>
        )}
      </div>
    </Shell>
  );
}
