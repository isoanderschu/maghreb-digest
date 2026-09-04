import { notFound } from "next/navigation";
import HeadlineRow from "@/components/HeadlineRow";
import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import ViewTabs from "@/components/ViewTabs";
import VoiceRow from "@/components/VoiceRow";
import {
  availableCountries,
  getDigest,
  groupedHeadlines,
  overview,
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
  const items = overview(digest, 14);
  const rankedIds = new Set(
    items.flatMap((it) => [it.lead.id, ...it.related.map((r) => r.id)]),
  );

  // Everything ingested today, grouped by topic — the completeness backstop
  // that makes aggressive ranking safe. One row per story, not per article.
  const { groups, offBeat } = groupedHeadlines(digest);
  const inScope = groups.reduce((n, g) => n + g.stories.length, 0);

  const failed = digest.source_health.filter((s) => s.count === 0);

  // For the X-only view: every post, under the story it comments on.
  const commented = digest.stories.filter((s) => (s.posts ?? []).length > 0);
  const residue = digest.voices ?? [];
  const postCount =
    commented.reduce((n, s) => n + (s.posts ?? []).length, 0) + residue.length;

  return (
    <Shell
      title={digest.display_name}
      date={digest.digest_date}
      stats={[
        `${digest.stats.articles} articles`,
        `${digest.source_health.length} sources`,
        `${digest.stats.stories} stories`,
      ]}
      current={country}
      available={available}
    >
      <ViewTabs>
        <section className="v-news">
          <div className="section-head">
            <h2>{digest.display_name} news overview</h2>
            <span className="note">most relevant first, and varied</span>
          </div>

          {items.length === 0 ? (
            <p className="empty">No stories passed the filters for this window.</p>
          ) : (
            items.map((item, i) => (
              <div key={item.lead.id} className="thread">
                <StoryBlock
                  story={item.lead}
                  digestDate={digest.digest_date}
                  featured={i === 0}
                />
                {/* One running story, not N entries. Twenty separate Ceuta
                    stories took a quarter of the shortlist on a real day. */}
                {item.related.length > 0 && (
                  <details className="thread-more">
                    <summary>
                      {item.label || "Also in this story"} — {item.related.length}{" "}
                      more
                    </summary>
                    <ul>
                      {item.related.map((r) => (
                        <li key={r.id}>
                          <a href={r.articles[0]?.url}>{r.headline_en}</a>
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            ))
          )}
        </section>

        <section className="v-x">
          <div className="section-head">
            <h2>X / Twitter</h2>
            <span className="note">
              <span className="count-box">{postCount}</span> posts from tracked
              accounts
            </span>
          </div>

          {/* Only in the X view: the posts that are already shown in place
              inside their story block above, gathered in one list. */}
          <div className="x-attached">
            {commented.length === 0 && residue.length === 0 && (
              <p className="empty">
                No posts from the tracked accounts in this window.
              </p>
            )}
            {commented.map((story) => (
              <div className="xgroup" key={story.id}>
                <div className="xgroup-story">{story.headline_en}</div>
                {(story.posts ?? []).map((p) => (
                  <VoiceRow key={p.id} post={p} />
                ))}
              </div>
            ))}
          </div>

          {residue.length > 0 && (
            <>
              <div className="xgroup-label">Matching no story today</div>
              <div className="voices voices-loose">
                {residue.map((p) => (
                  <VoiceRow key={p.id} post={p} />
                ))}
              </div>
            </>
          )}
        </section>

        <section className="v-headlines">
          <div className="section-head">
            <h2>All headlines</h2>
            <span className="note">
              <span className="count-box">{inScope}</span> stories by topic
              {offBeat.length > 0 && (
                <>
                  {" · "}
                  <span className="count-box count-box-muted">
                    {offBeat.length}
                  </span>{" "}
                  not relevant
                </>
              )}
            </span>
          </div>

          <details className="sweep">
            <summary>
              Show everything ingested today, grouped by topic — including
              stories the ranking pushed down
            </summary>
            <div>
              {/* Collapsed by default: the count alone answers "was there
                  anything in the economy today", and opening a section is one
                  click. */}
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

              {/* Kept rather than dropped, and this is the point of the whole
                  view: a story we judged wrongly has to stay findable. The
                  ranked list can only be this aggressive because nothing
                  actually disappears. */}
              {offBeat.length > 0 && (
                <details className="tgroup tgroup-off">
                  <summary>
                    Judged not relevant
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
            {digest.junk_dropped &&
              Object.keys(digest.junk_dropped).length > 0 && (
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
                corroboration-only sources (Google-News-only outlets, which carry
                no section metadata to filter sport or foreign copy)
              </>
            )}
            .
            <div style={{ marginTop: 6 }}>
              <strong>Source health.</strong>{" "}
              {digest.source_health.map((s) => `${s.name} ${s.count}`).join(" · ")}
            </div>
            {failed.length > 0 && (
              <div className="bad" style={{ marginTop: 6 }}>
                Returned nothing this run: {failed.map((s) => s.name).join(", ")}
              </div>
            )}
            {digest.stats.labelled === 0 && (
              <div style={{ marginTop: 6 }}>
                English headlines and summaries are off — no{" "}
                <code>ANTHROPIC_API_KEY</code> was set when this digest was
                built, so stories fall back to their lead headline.
              </div>
            )}
          </div>
        </section>
      </ViewTabs>
    </Shell>
  );
}
