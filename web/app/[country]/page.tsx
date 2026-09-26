import { notFound } from "next/navigation";
import HeadlineRow from "@/components/HeadlineRow";
import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import ViewTabs from "@/components/ViewTabs";
import XPeople from "@/components/XPeople";
import {
  availableCountries,
  getDigest,
  groupedHeadlines,
  overview,
  xPeople,
} from "@/lib/data";
import { dayTimeLabel } from "@/lib/format";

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

  // X section. The X view lists EVERY post, attached ones included (with the
  // story they comment on as context), grouped by person. The standard view
  // already shows attached posts inside their stories, so its X section lists
  // only the posts matching no story - grouped the same way.
  const commented = digest.stories.filter((s) => (s.posts ?? []).length > 0);
  const residue = digest.voices ?? [];
  const everyone = xPeople([
    ...commented.flatMap((s) =>
      (s.posts ?? []).map((post) => ({ post, story: s.headline_en })),
    ),
    ...residue.map((post) => ({ post, story: null })),
  ]);
  const unattached = xPeople(residue.map((post) => ({ post, story: null })));
  const postCount =
    commented.reduce((n, s) => n + (s.posts ?? []).length, 0) + residue.length;
  const hidden = Math.max(0, (digest.stats.x_posts ?? 0) - postCount);
  const since = new Date(
    Date.parse(digest.generated_at) - digest.window_hours * 3_600_000,
  ).toISOString();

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
            // One story per entry, never a folded "N more" group: folding put
            // sixteen election stories under one campaign stop and hid them.
            items.map((item, i) => (
              <StoryBlock
                key={item.lead.id}
                story={item.lead}
                digestDate={digest.digest_date}
                featured={i === 0}
              />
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

          <p className="section-note">
            Relevant posts by the tracked accounts since {dayTimeLabel(since)},
            newest first. Not shown: their replies to other people
            {hidden > 0 && <>, and {hidden} {hidden === 1 ? "post" : "posts"} judged
            off-topic or too slight (greetings, self-promotion, one-line reactions)</>}.
          </p>

          {postCount === 0 && (
            <p className="empty">No posts from the tracked accounts in this window.</p>
          )}

          <div className="x-all">
            <XPeople people={everyone} anchor="xall" showStory />
          </div>

          {unattached.length > 0 && (
            <div className="x-residue">
              <div className="xgroup-label">Matching no story today</div>
              <XPeople people={unattached} anchor="xrest" showStory={false} />
            </div>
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
