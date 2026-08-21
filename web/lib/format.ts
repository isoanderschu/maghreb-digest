/** Pure presentation helpers, safe to import from client components.
 *
 *  These used to live in data.ts, but data.ts imports node:fs at module scope
 *  (getDigest, logoFor, avatarFor read manifests off disk), and any client
 *  component that imported from it would drag fs into the browser bundle and
 *  fail the build. VoiceRow became a client component when the post text was
 *  made click-to-expand, so the helpers it needs moved here. data.ts re-exports
 *  them, so existing server-side imports are unchanged. */

export type Alignment =
  | "state"
  | "palace_close"
  | "independent"
  | "critical"
  | "diaspora";

/** Reader-facing labels. These are a first pass and should be confirmed by her
 *  before the alignment-spread signal is trusted. */
export const ALIGNMENT_LABEL: Record<Alignment, string> = {
  state: "state",
  palace_close: "palace-close",
  independent: "independent",
  critical: "critical",
  diaspora: "diaspora",
};

/** Stable colour for a lettermark, so an outlet always looks the same. */
export function lettermark(sourceName: string): { text: string; hue: number } {
  const words = sourceName.replace(/[^\p{L}\s]/gu, " ").trim().split(/\s+/);
  const text =
    words.length > 1
      ? (words[0][0] + words[1][0]).toUpperCase()
      : sourceName.slice(0, 2).toUpperCase();
  let hash = 0;
  for (const ch of sourceName) hash = (hash * 31 + ch.charCodeAt(0)) % 360;
  return { text, hue: hash };
}

export function relativeTime(iso: string | null): string {
  if (!iso) return "";
  const hours = (Date.now() - new Date(iso).getTime()) / 3_600_000;
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  const days = Math.round(hours / 24);
  return `${days}d ago`;
}
