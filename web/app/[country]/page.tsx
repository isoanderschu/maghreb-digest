import { notFound } from "next/navigation";
import Shell from "@/components/Shell";
import SourceMark from "@/components/SourceMark";
import StoryBlock from "@/components/StoryBlock";
import {
  availableCountries,
  getDigest,
  rankedStories,
  relativeTime,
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

  // Everything ingested today, flat and unranked — the completeness backstop
  // that makes aggressive ranking safe.
  const allHeadlines = digest.stories
    .flatMap((s) => s.articles.map((a) => ({ article: a, story: s })))
    .sort((a, b) =>
      (b.article.published_at ?? "").localeCompare(a.article.published_at ?? ""),
    );

  const failed = digest.source_health.filter((s) => s.count === 0);

  return (
    <Shell
      title={digest.display_name}
      meta={`${digest.digest_date} · last ${digest.window_hours}h · ${digest.stats.articles} articles from ${digest.source_health.length} sources · ${digest.stats.stories} stories`}
      current={country}
      available={available}
    >
      <div className="section-head">
        <h2>What&rsquo;s being discussed</h2>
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

      <div className="section-head">
        <h2>All headlines</h2>
        <span className="note">{allHeadlines.length} items, newest first</span>
      </div>

      <details className="sweep">
        <summary>
          Show everything ingested today — including items the ranking pushed
          down and topics hidden by default
        </summary>
        <div>
          {allHeadlines.map(({ article, story }) => (
            <div className="headline-row" key={article.url}>
              <span className="who">
                <SourceMark sourceName={article.source_name} size={15} />
                {article.source_name}
              </span>
              <span className="what">
                <a
                  href={article.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  dir={article.lang === "ar" ? "rtl" : "ltr"}
                >
                  {article.title}
                </a>
                {rankedIds.has(story.id) && (
                  <span className="badge" style={{ marginLeft: 8 }}>
                    ranked
                  </span>
                )}
              </span>
              <time>{relativeTime(article.published_at)}</time>
            </div>
          ))}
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
