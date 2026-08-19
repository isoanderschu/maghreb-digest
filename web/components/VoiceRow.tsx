import SourceMark from "@/components/SourceMark";
import { ALIGNMENT_LABEL, relativeTime, type Post } from "@/lib/data";

const ARABIC = /[؀-ۿݐ-ݿ]/;

/** One elite voice on a story.
 *
 *  The English gloss leads, for the same reason the story summary does: she
 *  cannot skim a Spanish or Arabic post to work out what is being claimed. The
 *  original text sits underneath, because for a political scientist the exact
 *  wording of an accusation is the evidence.
 *
 *  The gloss attributes rather than asserts ("Haddad accuses…", not "Antena 3
 *  platformed…") — these are claims by interested parties, not reporting.
 *
 *  Deliberately NOT one big anchor: the "+N more today" count has to be its own
 *  link to the account, and HTML cannot nest one anchor inside another. */
export default function VoiceRow({ post }: { post: Post }) {
  const dir = ARABIC.test(post.text) ? "rtl" : "ltr";
  const notes: string[] = [];
  if (post.thread_parts > 1) notes.push(`thread of ${post.thread_parts}`);
  if (post.variants > 0) notes.push(`posted in ${post.variants + 1} languages`);

  return (
    <div className="voice">
      <a
        className="voice-main"
        href={post.url}
        target="_blank"
        rel="noopener noreferrer"
      >
        <span className="voice-meta">
          <SourceMark sourceName={post.author_name ?? post.handle} size={17} />
          <span className="src-name">{post.author_name ?? post.handle}</span>
          <span className="voice-handle">@{post.handle}</span>
          <span className="sep">·</span>
          <span className="voice-align">{ALIGNMENT_LABEL[post.alignment]}</span>
          {post.published_at && (
            <>
              <span className="sep">·</span>
              <time dateTime={post.published_at}>
                {relativeTime(post.published_at)}
              </time>
            </>
          )}
        </span>

        {post.gloss_en && <span className="voice-gloss">{post.gloss_en}</span>}

        <span className="voice-text" dir={dir}>
          {post.text}
        </span>
      </a>

      {(notes.length > 0 || post.also_posted > 0) && (
        <div className="voice-notes">
          {notes.join(" · ")}
          {notes.length > 0 && post.also_posted > 0 && " · "}
          {/* The suppressed posts are suppressed because they repeat this one,
              so they belong on X rather than expanded inline here. */}
          {post.also_posted > 0 && (
            <a
              href={`https://x.com/${post.handle}`}
              target="_blank"
              rel="noopener noreferrer"
            >
              +{post.also_posted} more today
            </a>
          )}
        </div>
      )}
    </div>
  );
}
