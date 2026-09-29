"use client";

import { useState } from "react";
import Avatar from "@/components/Avatar";
import { relativeTime } from "@/lib/format";
// Type-only, so it is erased at build and never pulls data.ts's node:fs into
// this client bundle.
import type { Post, PostCopy } from "@/lib/data";

const ARABIC = /[؀-ۿݐ-ݿ]/;
const dirOf = (text: string) => (ARABIC.test(text) ? "rtl" : "ltr");

/** "Samir Bennis argues that…" -> "Argues that…". The name already sits on
 *  the row above, so the gloss starts with the verb. Only an exact leading
 *  name is cut: a gloss about someone else ("Rachid Sekak argues…" on a
 *  Maghreb Émergent post) keeps its subject. */
function verbFirst(gloss: string, name: string): string {
  if (!gloss.toLowerCase().startsWith(name.toLowerCase() + " ")) return gloss;
  const rest = gloss.slice(name.length + 1);
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}

/** One elite voice on a story.
 *
 *  The English gloss IS the row: "Haddad claims…", "Bennis argues…". It leads
 *  and it attributes rather than asserts, because these are claims by
 *  interested parties, not reporting. The original post text — the exact
 *  wording, which for a political scientist is the evidence — is collapsed
 *  behind a click, so a screen of commentary stays skimmable and a reader opens
 *  only the ones she wants to quote.
 *
 *  Opening a row shows everything she needs so she never has to go to X: every
 *  part of a thread and the full quoted post.
 *
 *  `story` is the headline of the story the post was attached to, shown as
 *  context in the X view (in the news view the post already sits under it). */
export default function VoiceRow({
  post,
  story = null,
}: {
  post: Post;
  story?: string | null;
}) {
  const [open, setOpen] = useState(false);

  const parts: PostCopy[] = post.parts ?? [];

  // Other-language copies of the same post are never shown or mentioned: the
  // pipeline keeps English > French > Arabic > Spanish and that one is enough.
  const notes: string[] = [];
  if (post.thread_parts > 1) notes.push(`thread of ${post.thread_parts}`);

  const name = post.author_name ?? post.handle;
  // With no gloss (triage failed) there is nothing to lead with, so the text
  // itself has to show; the toggle would otherwise hide the only content.
  const hasGloss = Boolean(post.gloss_en);

  return (
    <div className="voice">
      <div className="voice-meta">
        <Avatar src={post.avatar} name={name} size={20} />
        <span className="src-name">{name}</span>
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

      {story && <div className="voice-context">On: {story}</div>}

      {hasGloss && (
        <button
          type="button"
          className="voice-gloss"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {verbFirst(post.gloss_en!, name)}
        </button>
      )}

      {(open || !hasGloss) && (
        <div className="voice-body">
          {parts.length > 1 ? (
            parts.map((part, i) => (
              <a
                key={part.id}
                className="voice-text voice-part"
                href={part.url ?? post.url}
                target="_blank"
                rel="noopener noreferrer"
                dir={dirOf(part.text)}
              >
                <span className="voice-part-n">{i + 1}/{parts.length}</span>{" "}
                {part.text}
              </a>
            ))
          ) : (
            <a
              className="voice-text"
              href={post.url}
              target="_blank"
              rel="noopener noreferrer"
              dir={dirOf(post.text)}
            >
              {post.text}
            </a>
          )}

          {post.quoted && post.quoted.text && (
            <div className="voice-quoted" dir={dirOf(post.quoted.text)}>
              <span className="voice-copy-label">@{post.quoted.handle ?? "?"}:</span>{" "}
              {post.quoted.text}
            </div>
          )}

        </div>
      )}

      {notes.length > 0 && <div className="voice-notes">{notes.join(" · ")}</div>}
    </div>
  );
}
