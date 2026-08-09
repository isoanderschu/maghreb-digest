import SourceMark from "@/components/SourceMark";
import Thumb from "@/components/Thumb";
import { outletCount, relativeTime, type Article, type Story } from "@/lib/data";

function isRTL(lang: string) {
  return lang === "ar";
}

function SourceRow({
  article,
  lead = false,
}: {
  article: Article;
  lead?: boolean;
}) {
  return (
    <a
      className={lead ? "src src-lead" : "src"}
      href={article.url}
      target="_blank"
      rel="noopener noreferrer"
    >
      <span className="src-meta">
        <SourceMark sourceName={article.source_name} size={lead ? 20 : 17} />
        <span className="src-name">{article.source_name}</span>
        {article.published_at && (
          <>
            <span className="sep">·</span>
            <time dateTime={article.published_at}>
              {relativeTime(article.published_at)}
            </time>
          </>
        )}
      </span>
      {/* Headline stays in the source language; the English summary above is
          what makes the story scannable. */}
      <span className="src-title" dir={isRTL(article.lang) ? "rtl" : "ltr"}>
        {article.title}
      </span>
    </a>
  );
}

export default function StoryBlock({
  story,
  featured = false,
}: {
  story: Story;
  featured?: boolean;
}) {
  const lead = story.articles.find((a) => a.is_lead) ?? story.articles[0];
  const rest = story.articles.filter((a) => a !== lead);
  const shown = rest.slice(0, featured ? 4 : 3);
  const hidden = rest.slice(shown.length);
  const outlets = outletCount(story);

  return (
    <article className={featured ? "story story-featured" : "story"}>
      <div className="story-head">
        <h3>{story.headline_en || lead.title}</h3>
        <div className="tags">
          {outlets > 1 && (
            <span className="badge badge-count">{`${outlets} outlets`}</span>
          )}
          {story.day_n > 1 && <span className="badge">day {story.day_n}</span>}
          {story.is_press_freedom && (
            <span className="badge press">press freedom</span>
          )}
        </div>
      </div>

      {story.summary_en && <p className="summary">{story.summary_en}</p>}

      <div className="story-body">
        {story.image_url && (
          <Thumb src={story.image_url} href={lead.url} featured={featured} />
        )}
        <div className="sources">
          <SourceRow article={lead} lead />
          {shown.map((a) => (
            <SourceRow key={a.url} article={a} />
          ))}
          {hidden.length > 0 && (
            <details className="more">
              <summary>
                {hidden.length} more {hidden.length === 1 ? "report" : "reports"}
              </summary>
              <div className="sources">
                {hidden.map((a) => (
                  <SourceRow key={a.url} article={a} />
                ))}
              </div>
            </details>
          )}
        </div>
      </div>
    </article>
  );
}
