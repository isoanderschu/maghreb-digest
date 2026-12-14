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
 *  by calendar day relative to `ref`. One wording across the site (never
 *  "9d ago" - from three days on, show the date). */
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

/** For X posts: hours while under a day ("7h ago"), then day words. Only for
 *  the browser (components/RelativeTime): it depends on the reader's clock. */
export function relativeTime(iso: string | null, now: number): string {
  if (!iso) return "";
  const hours = (now - new Date(iso).getTime()) / 3_600_000;
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  return daysAgo(iso, new Date(now));
}

/** "today 05:40" / "yesterday 22:40" / "12 Oct 18:05", all in Berlin time,
 *  where she reads; the day word is counted from the edition's date (the
 *  build runs at 06:xx Berlin, so the edition date is the Berlin date). Day
 *  AND time in one zone - a UTC day word next to a Berlin clock put
 *  "yesterday 00:30" on an article from 00:30 that same morning. */
export function berlinWhen(iso: string, digestDate: string): string {
  const d = new Date(iso);
  const day = d.toLocaleDateString("en-CA", { timeZone: "Europe/Berlin" });
  const time = d.toLocaleTimeString("en-GB", {
    hour: "2-digit", minute: "2-digit", timeZone: "Europe/Berlin",
  });
  const diff = Math.round((Date.parse(`${digestDate}T00:00:00Z`) - Date.parse(`${day}T00:00:00Z`)) / 86_400_000);
  if (diff <= 0) return `today ${time}`;
  if (diff === 1) return `yesterday ${time}`;
  const label = d.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "Europe/Berlin" });
  return `${label} ${time}`;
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
