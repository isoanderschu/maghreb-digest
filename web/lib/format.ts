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

/** "today" / "yesterday" / "2d ago", then the publishing date ("19 Sept"),
 *  by calendar day relative to `ref`. One wording across the site (Tonio,
 *  2026-09-29: never "9d ago" - from three days on, show the date). */
export function daysAgo(iso: string | null, ref: Date): string {
  if (!iso) return "";
  const when = new Date(iso);
  const day = (d: Date) => Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
  const days = Math.round((day(ref) - day(when)) / 86_400_000);
  if (days <= 0) return "today";
  if (days === 1) return "yesterday";
  if (days === 2) return "2d ago";
  return shortDate(when);
}

/** "19 Sept" - the date alone, for anything three or more days old. */
export function shortDate(d: Date): string {
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
}

/** For X posts: hours while under a day ("7h ago"), then day words. */
export function relativeTime(iso: string | null): string {
  if (!iso) return "";
  const hours = (Date.now() - new Date(iso).getTime()) / 3_600_000;
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  return daysAgo(iso, new Date());
}

/** Each digest's local time. Iraq (UTC+3) is two to three hours ahead of the
 *  Maghreb, so one fixed zone put late-evening Baghdad posts under the wrong
 *  date heading. */
export const TIME_ZONES: Record<string, string> = {
  morocco: "Africa/Casablanca",
  algeria: "Africa/Algiers",
  tunisia: "Africa/Tunis",
  iraq: "Asia/Baghdad",
};

/** "Thu 25 Sep" in the country's local time, for the date headings in the X
 *  section. Real dates rather than "today": a 48-hour window spans three dates. */
export function dayLabel(iso: string | null, timeZone = "Africa/Casablanca"): string {
  if (!iso) return "Undated";
  return new Date(iso).toLocaleDateString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
    timeZone,
  });
}

/** "Thu 24 Sep, 10:47" in Maghreb local time. */
export function dayTimeLabel(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "Africa/Casablanca",
  });
}
