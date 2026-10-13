import Collapse from "@/components/Collapse";
import SourceMark from "@/components/SourceMark";
import Thumb from "@/components/Thumb";
import VoiceRow from "@/components/VoiceRow";
import { berlinWhen, daysAgo } from "@/lib/format";
import {
  dayLabel,
  logoFor,
  outletCount,
  type Article,
  type Story,
} from "@/lib/data";

/** Posts shown under a story before "Show all": Iraq's accounts write ~10x
 *  Morocco's volume, and one busy story could carry a dozen. Collapsed, never
 *  dropped - every post stays one click away (Tonio, 2026-09-26/27). */
const POSTS_SHOWN = 5;

/** "Latest report" (Tonio, 2026-10-13; idea from Codex, bridge thread
 *  freshness-day-behind). The lead is picked for its image and length, not its
 *  date, so on 13/10 four of the 56 top stories showed a lead 6-15 hours older
 *  than their newest article - a fresh development sat unseen in the list.
 *  The newest article is shown right under the lead when it is at least this
 *  much newer. It says there is newer reporting, not that something new
 *  happened. */
const LATEST_GAP_HOURS = 3;

function ts(a: Article): number {
  return a.published_at ? Date.parse(a.published_at) : NaN;
}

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
  digestDate,
  lead = false,
}: {
  article: Article;
  digestDate: string;
  lead?: boolean;
}) {
  return (
    <>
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
              {daysAgo(article.published_at, new Date(`${digestDate}T00:00:00Z`))}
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
    {(article.translations ?? []).map((t) => (
      <a
        key={t.url}
        className="src-alt"
        href={t.url}
        target="_blank"
        rel="noopener noreferrer"
        lang={t.lang}
        dir={isRTL(t.lang) ? "rtl" : "ltr"}
        title={t.title}
      >
        {LANG_LINK[t.lang] ?? t.lang} ↗
      </a>
    ))}
    </>
  );
}

/** Label for the link to a translated copy, in that copy's own language. */
const LANG_LINK: Record<string, string> = { ar: "النسخة العربية", fr: "Version française", en: "English version" };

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
  const newest = story.articles.reduce<Article | null>(
    (best, a) => (!Number.isNaN(ts(a)) && (best === null || ts(a) > ts(best)) ? a : best),
    null,
  );
  const latest =
    newest && newest !== lead && ts(newest) - ts(lead) >= LATEST_GAP_HOURS * 3_600_000
      ? newest
      : null;
  const rest = story.articles.filter((a) => a !== lead && a !== latest);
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
          <SourceRow article={lead} digestDate={digestDate} lead />
          {latest && latest.published_at && (
            <div className="latest">
              <div className="latest-label">
                {`Latest report · ${berlinWhen(latest.published_at, digestDate)}`}
              </div>
              <SourceRow article={latest} digestDate={digestDate} />
            </div>
          )}
          {rich && rest.slice(0, 3).map((a) => (
            <SourceRow key={a.url} article={a} digestDate={digestDate} />
          ))}
          {rich && rest.length > 3 && (
            <Collapse count={outlets} label="Show all {n} outlets reporting this">
              {rest.slice(3).map((a) => (
                <SourceRow key={a.url} article={a} digestDate={digestDate} />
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
          {posts.slice(0, POSTS_SHOWN).map((p) => (
            <VoiceRow key={p.id} post={p} />
          ))}
          {posts.length > POSTS_SHOWN && (
            <Collapse count={posts.length} label="Show all {n} posts on this">
              {posts.slice(POSTS_SHOWN).map((p) => (
                <VoiceRow key={p.id} post={p} />
              ))}
            </Collapse>
          )}
        </div>
      )}
    </article>
  );
}
