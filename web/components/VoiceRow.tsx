"use client";

import { useState } from "react";
import Avatar from "@/components/Avatar";
import { ALIGNMENT_LABEL, relativeTime } from "@/lib/format";
// Type-only, so it is erased at build and never pulls data.ts's node:fs into
// this client bundle.
import type { Post, PostCopy } from "@/lib/data";

const ARABIC = /[؀-ۿݐ-ݿ]/;
const dirOf = (text: string) => (ARABIC.test(text) ? "rtl" : "ltr");

/** One elite voice on a story.
 *
 *  The English gloss IS the row: "Haddad claims…", "Bennis argues…". It leads
 *  and it attributes rather than asserts, because these are claims by
 *  interested parties, not reporting. The original post text — the exact
 *  wording, which for a political scientist is the evidence — is collapsed
 *  behind a click, so a screen of commentary stays skimmable and a reader opens
 *  only the ones she wants to quote.
 *
 *  Opening a row shows everything we hold, so she never has to go to X: every
 *  part of a thread, the full quoted post, and each other-language copy with
 *  its own text.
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
  const variants: PostCopy[] = Array.isArray(post.variants) ? post.variants : [];
  const variantCount = Array.isArray(post.variants)
    ? post.variants.length
    : (post.variants ?? 0);

  const notes: string[] = [];
  if (post.thread_parts > 1) notes.push(`thread of ${post.thread_parts}`);
  if (variantCount > 0) {
    const langs = variants.map((v) => (v.lang ?? "").toUpperCase()).filter(Boolean);
    notes.push(
      langs.length > 0
        ? `also posted in ${langs.join(", ")}`
        : `posted in ${variantCount + 1} languages`,
    );
  }
  if (post.quoted) notes.push(`quoting @${post.quoted.handle ?? "?"}`);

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

      {story && <div className="voice-context">On: {story}</div>}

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

          {variants.map((v) => {
            const label = (
              <span className="voice-copy-label">
                {(v.lang ?? "").toUpperCase() || "Other"} version:
              </span>
            );
            const vparts = v.parts ?? [];
            return vparts.length > 1 ? (
              <div key={v.id} className="voice-variant">
                {label}
                {vparts.map((part, i) => (
                  <a
                    key={part.id}
                    className="voice-text voice-part"
                    href={part.url ?? v.url ?? post.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    dir={dirOf(part.text)}
                  >
                    <span className="voice-part-n">{i + 1}/{vparts.length}</span>{" "}
                    {part.text}
                  </a>
                ))}
              </div>
            ) : (
              <a
                key={v.id}
                className="voice-text voice-variant"
                href={v.url ?? post.url}
                target="_blank"
                rel="noopener noreferrer"
                dir={dirOf(v.text)}
              >
                {label} {v.text}
              </a>
            );
          })}
        </div>
      )}

      {notes.length > 0 && <div className="voice-notes">{notes.join(" · ")}</div>}
    </div>
  );
}
