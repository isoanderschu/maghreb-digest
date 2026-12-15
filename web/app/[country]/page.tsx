import type { Metadata } from "next";
import { notFound } from "next/navigation";
import HeadlineRow from "@/components/HeadlineRow";
import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import ResearchList from "@/components/ResearchList";
import ViewTabs from "@/components/ViewTabs";
import XPeople from "@/components/XPeople";
import {
  availableCountries,
  getDigest,
  groupedHeadlines,
  overview,
  visibleStories,
  xPeople,
  type Digest,
} from "@/lib/data";

// Only the countries built at deploy time exist; any other path is a 404
// without rendering anything.
export const dynamicParams = false;

export function generateStaticParams() {
  return availableCountries().map((country) => ({ country }));
}

/** Invisible markers for the freshness check (app/api/cron/freshness): it
 *  reads the LIVE page, so a run that never happened, a failed deploy or a
 *  stale build all show up as an old digest-date. */
export async function generateMetadata({
  params,
}: {
  params: Promise<{ country: string }>;
}): Promise<Metadata> {
  const { country } = await params;
  const digest = getDigest(country);
  if (!digest) return {};
  return {
    other: {
      "digest-date": digest.digest_date,
      "digest-generated": digest.generated_at,
      "digest-visible": String(digest.stats?.visible ?? 0),
    },
  };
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
  const { groups } = groupedHeadlines(digest);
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
  // What the Overview actually shows: posts under the overview stories plus
  // the unattached ones. The X view shows every post.
  const overviewPostCount =
    items.reduce((n, it) => n + (it.lead.posts ?? []).length, 0) + residue.length;
  // Counts in the header are what she can find on the page: off-topic
  // stories are not shown, so they are not counted.
  const shown = visibleStories(digest);
  const shownArticles = shown.reduce((n, s) => n + s.articles.length, 0);


  return (
    <Shell
      title={digest.display_name}
      date={digest.digest_date}
      stats={[
        `${shownArticles} articles`,
        `${digest.source_health.length} sources`,
        `${shown.length} stories`,
      ]}
      current={country}
      available={available}
    >
      <ViewTabs research={Array.isArray(digest.research)}>
        <section className="v-news">
          <div className="section-head">
            <h2>{digest.display_name} news overview</h2>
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
              <span className="count-box xcount-all">{postCount}</span>
              <span className="count-box xcount-overview">{overviewPostCount}</span>{" "}
              posts from tracked accounts
            </span>
          </div>

          {postCount === 0 && (
            <p className="empty">No posts from the tracked accounts in this window.</p>
          )}

          <div className="x-all">
            <XPeople people={everyone} showStory />
          </div>

          {unattached.length > 0 && (
            <div className="x-residue">
              <div className="xgroup-label">More commentary</div>
              <XPeople people={unattached} showStory={false} />
            </div>
          )}
        </section>

        <AllHeadlines
          variant="hl-overview"
          open={false}
          groups={groups}
          inScope={inScope}
          rankedIds={rankedIds}
          digest={digest}
          failed={failed}
        />

        {Array.isArray(digest.research) && (
          <section className="v-research">
            <div className="section-head">
              <h2>Research</h2>
              <span className="note">
                <span className="count-box">{digest.research.length}</span>{" "}
                {digest.research.length === 1 ? "article" : "articles"}
                {digest.research[0] ? ` from ${digest.research[0].source}` : ""}, last{" "}
                {digest.research_days ?? 10} days
              </span>
            </div>
            <ResearchList
              items={digest.research}
              country={digest.display_name}
              digestDate={digest.digest_date}
              days={digest.research_days ?? 10}
            />
          </section>
        )}

        <AllHeadlines
          variant="hl-tab"
          open
          groups={groups}
          inScope={inScope}
          rankedIds={rankedIds}
          digest={digest}
          failed={failed}
        />
      </ViewTabs>
    </Shell>
  );
}

/** The All headlines section. Rendered twice: collapsed at the bottom of the
 *  Overview (above Research), and opened in its own "All headlines" view. */
function AllHeadlines({
  variant,
  open,
  groups,
  inScope,
  rankedIds,
  digest,
  failed,
}: {
  variant: string;
  open: boolean;
  groups: ReturnType<typeof groupedHeadlines>["groups"];
  inScope: number;
  rankedIds: Set<string>;
  digest: Digest;
  failed: Digest["source_health"];
}) {
  return (
    <section className={`v-headlines ${variant}`}>
      <div className="section-head">
        <h2>All headlines</h2>
        <span className="note">
          <span className="count-box">{inScope}</span> stories by topic
        </span>
      </div>

      <details className="sweep" open={open}>
        <summary>Show all of today&apos;s stories, by topic</summary>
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
                    digestDate={digest.digest_date}
                    ranked={rankedIds.has(story.id)}
                  />
                ))}
              </div>
            </details>
          ))}
        </div>
      </details>

      <div className="health">
        <div>
          <strong>Articles collected per source.</strong>{" "}
          {digest.source_health.map((s) => `${s.name} ${s.count}`).join(" · ")}
        </div>
        {failed.length > 0 && (
          <div className="bad" style={{ marginTop: 6 }}>
            No articles received today: {failed.map((s) => s.name).join(", ")}
          </div>
        )}
        {digest.stats.labelled === 0 && (
          <div style={{ marginTop: 6 }}>English headlines unavailable today.</div>
        )}
      </div>
    </section>
  );
}
