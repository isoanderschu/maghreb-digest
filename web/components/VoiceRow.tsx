"use client";

import { useState } from "react";
import Avatar from "@/components/Avatar";
import { ALIGNMENT_LABEL, relativeTime } from "@/lib/format";
// Type-only, so it is erased at build and never pulls data.ts's node:fs into
// this client bundle.
import type { Post } from "@/lib/data";

const ARABIC = /[؀-ۿݐ-ݿ]/;

/** One elite voice on a story.
 *
 *  The English gloss IS the row: "Haddad claims…", "Bennis argues…". It leads
 *  and it attributes rather than asserts, because these are claims by
 *  interested parties, not reporting. The original post text — the exact
 *  wording, which for a political scientist is the evidence — is collapsed
 *  behind a click, so a screen of commentary stays skimmable and a reader opens
 *  only the ones she wants to quote.
 *
 *  The gloss links to the tweet; a separate toggle reveals the text. They must
 *  be separate controls because a button cannot nest inside an anchor, and the
 *  "+N more today" count is a third link (to the account). */
export default function VoiceRow({ post }: { post: Post }) {
  const [open, setOpen] = useState(false);
  const dir = ARABIC.test(post.text) ? "rtl" : "ltr";

  const notes: string[] = [];
  if (post.thread_parts > 1) notes.push(`thread of ${post.thread_parts}`);
  if (post.variants > 0) notes.push(`posted in ${post.variants + 1} languages`);

  const name = post.author_name ?? post.handle;
  // With no gloss (triage failed) there is nothing to lead with, so the text
  // itself has to show; the toggle would otherwise hide the only content.
  const hasGloss = Boolean(post.gloss_en);

  return (
    <div className="voice">
      <div className="voice-meta">
        <Avatar src={post.avatar} name={name} size={20} />
        <span className="src-name">{name}</span>
        <span className="voice-handle">@{post.handle}</span>
        <span className="sep">·</span>
        <span className="voice-align">{ALIGNMENT_LABEL[post.alignment]}</span>
        {post.published_at && (
          <>
            <span className="sep">·</span>
            <a
              className="voice-link"
              href={post.url}
              target="_blank"
              rel="noopener noreferrer"
            >
              <time dateTime={post.published_at}>
                {relativeTime(post.published_at)}
              </time>
            </a>
          </>
        )}
      </div>

      {hasGloss && (
        <button
          type="button"
          className="voice-gloss"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {post.gloss_en}
          <span className="voice-expand">{open ? "− hide" : "+ post"}</span>
        </button>
      )}

      {(open || !hasGloss) && (
        <a
          className="voice-text"
          href={post.url}
          target="_blank"
          rel="noopener noreferrer"
          dir={dir}
        >
          {post.text}
        </a>
      )}

      {(notes.length > 0 || post.also_posted > 0) && (
        <div className="voice-notes">
          {notes.join(" · ")}
          {notes.length > 0 && post.also_posted > 0 && " · "}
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
