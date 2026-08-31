import Collapse from "@/components/Collapse";
import StoryVote from "@/components/StoryVote";
import SourceMark from "@/components/SourceMark";
import Thumb from "@/components/Thumb";
import VoiceRow from "@/components/VoiceRow";
import {
  dayLabel,
  logoFor,
  outletCount,
  relativeTime,
  type Article,
  type Story,
} from "@/lib/data";

function isRTL(lang: string) {
  return lang === "ar";
}

/** Direction from the text itself, not from metadata.
 *
 *  The story headline is normally English, but an unlabelled story falls back to
 *  its lead's own headline - and that fallback is written into headline_en, so
 *  the field being non-empty says nothing about its language. Checking the
 *  characters is the only reliable test. */
const ARABIC = /[؀-ۿݐ-ݿ]/;
function dirOf(text: string): "rtl" | "ltr" {
  return ARABIC.test(text) ? "rtl" : "ltr";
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
  digestDate,
  featured = false,
}: {
  story: Story;
  digestDate: string;
  featured?: boolean;
}) {
  const lead = story.articles.find((a) => a.is_lead) ?? story.articles[0];
  const rest = story.articles.filter((a) => a !== lead);
  const outlets = outletCount(story);
  const since = dayLabel(story, digestDate);
  const posts = story.posts ?? [];

  /* Anything several outlets carried gets the full treatment: image left,
     headline, short summary, and every article listed. Collapsing those behind
     a "3 more reports" toggle hid exactly the thing that makes a story worth
     her attention - who else picked it up, and how they worded it.

     A single-outlet story has nothing to compare, so the same layout left a
     176px image beside one lonely row. Those get a compact block instead. */
  const rich = featured || outlets > 1;

  const cls = [
    "story",
    featured ? "story-featured" : rich ? "story-multi" : "story-single",
  ].join(" ");

  return (
    <article className={cls}>
      <div className="story-head">
        <h3 dir={dirOf(story.headline_en || lead.title)}>
          {story.headline_en || lead.title}
        </h3>
        <div className="tags">
          {outlets > 1 && (
            <span className="badge badge-count">{`${outlets} outlets`}</span>
          )}
          {since && <span className="when">{since}</span>}
        </div>
      </div>

      {story.summary_en && <p className="summary">{story.summary_en}</p>}

      {/* Ongoing calibration from ordinary reading. The bulk /label page
          bootstraps the set; this keeps it growing without a labelling session,
          and it is the only place the ACTUAL reader's judgement can enter. */}
      <StoryVote id={story.id} headline={story.headline_en} />

      <div className="story-body">
        <Thumb
          src={story.image_url}
          href={lead.url}
          featured={featured}
          logo={logoFor(lead.source_name)}
          name={lead.source_name}
        />
        {/* Show the lead plus three more outlets; anything past four collapses
            behind a button. Who else carried a story is the most useful thing
            about a cluster, so it is one click away, never truncated — but a
            story a dozen papers ran should not bury the X commentary under it
            or push the next story off the screen. */}
        <div className="sources">
          <SourceRow article={lead} lead />
          {rich && rest.slice(0, 3).map((a) => (
            <SourceRow key={a.url} article={a} />
          ))}
          {rich && rest.length > 3 && (
            <Collapse count={outlets} label="Show all {n} outlets reporting this">
              {rest.slice(3).map((a) => (
                <SourceRow key={a.url} article={a} />
              ))}
            </Collapse>
          )}
        </div>
      </div>

      {/* Commentary sits INSIDE the story block rather than in a column of its
          own. Measured over a week, no post on these account lists carried an
          event the outlets did not already have — what they add is a position,
          and a position is only legible next to the thing it is about. */}
      {posts.length > 0 && (
        <div className="voices">
          <div className="voices-head">On X</div>
          {posts.map((p) => (
            <VoiceRow key={p.id} post={p} />
          ))}
        </div>
      )}
    </article>
  );
}
