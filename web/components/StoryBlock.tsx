import {
  ALIGNMENT_LABEL,
  alignmentSpread,
  relativeTime,
  type Article,
  type Story,
} from "@/lib/data";

function isRTL(lang: string) {
  return lang === "ar";
}

function SourceRow({ article }: { article: Article }) {
  return (
    <div className="src">
      <div className="src-meta">
        <span className={`dot align-${article.alignment}`} />
        <span className="src-name">{article.source_name}</span>
        <span>·</span>
        <span>{ALIGNMENT_LABEL[article.alignment] ?? article.alignment}</span>
        {article.published_at && (
          <>
            <span>·</span>
            <time dateTime={article.published_at}>
              {relativeTime(article.published_at)}
            </time>
          </>
        )}
      </div>
      {/* Headline stays in the source language; the English summary above is
          what makes the story scannable. */}
      <a
        className="src-title"
        href={article.url}
        target="_blank"
        rel="noopener noreferrer"
        dir={isRTL(article.lang) ? "rtl" : "ltr"}
      >
        {article.title}
      </a>
    </div>
  );
}

export default function StoryBlock({ story }: { story: Story }) {
  const lead = story.articles.find((a) => a.is_lead) ?? story.articles[0];
  const rest = story.articles.filter((a) => a !== lead);
  const visible = rest.slice(0, 3);
  const hidden = rest.slice(3);
  const outlets = new Set(story.articles.map((a) => a.source_name)).size;
  const spread = alignmentSpread(story);

  return (
    <article className="story">
      <div className="story-head">
        <h3>{story.headline_en || lead.title}</h3>
        {story.day_n > 1 && <span className="badge">day {story.day_n}</span>}
        {story.is_press_freedom && (
          <span className="badge press">press freedom</span>
        )}
      </div>

      {story.summary_en ? (
        <p className="summary">{story.summary_en}</p>
      ) : (
        <p className="summary missing">
          No English summary — labelling did not run for this story.
        </p>
      )}

      <div className="story-body">
        {story.image_url && (
          /* Plain <img>: these are arbitrary publisher hosts, so next/image
             would need every domain whitelisted up front. */
          <img
            className="thumb"
            src={story.image_url}
            alt=""
            loading="lazy"
            referrerPolicy="no-referrer"
          />
        )}
        <div className="sources">
          <SourceRow article={lead} />
          {visible.map((a) => (
            <SourceRow key={a.url} article={a} />
          ))}
          {hidden.length > 0 && (
            <details>
              <summary className="src-meta" style={{ cursor: "pointer" }}>
                {hidden.length} more {hidden.length === 1 ? "report" : "reports"}
              </summary>
              <div className="sources" style={{ marginTop: 11 }}>
                {hidden.map((a) => (
                  <SourceRow key={a.url} article={a} />
                ))}
              </div>
            </details>
          )}
        </div>
      </div>

      <div className="story-foot">
        <span>
          {outlets} {outlets === 1 ? "outlet" : "outlets"}
        </span>
        <span>{story.topic}</span>
        {outlets > 1 && (
          <span
            className="spread"
            title="Shannon entropy over the political alignment of the covering outlets. Low means one camp is talking; high means the coverage is contested."
          >
            alignment spread
            <span className="spread-bar">
              <i style={{ width: `${Math.round(spread * 100)}%` }} />
            </span>
          </span>
        )}
      </div>
    </article>
  );
}
