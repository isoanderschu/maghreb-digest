import fs from "node:fs";
import path from "node:path";

export {
  ALIGNMENT_LABEL,
  lettermark,
  relativeTime,
  type Alignment,
} from "@/lib/format";
import { type Alignment } from "@/lib/format";

export type Article = {
  source_name: string;
  /** Editorial organisation. Hespress AR and FR share one - see outletCount. */
  newsroom: string | null;
  alignment: Alignment;
  title: string;
  url: string;
  lang: string;
  published_at: string | null;
  is_lead: boolean;
};

/** A post by a named public figure, shown as commentary on a story.
 *
 *  Never a story in its own right: on the Morocco and Algeria account lists,
 *  measured over a week, no post carried an event the outlets did not already
 *  have. `also_posted` is how many further posts that account made today which
 *  the per-author caps kept off the page — surfaced rather than hidden, because
 *  "this person said this once" and "…fifteen times" are different facts. */
export type Post = {
  id: string;
  handle: string;
  author_name: string | null;
  alignment: Alignment;
  /** One-sentence English rendering of the argument. Null only if triage failed. */
  gloss_en: string | null;
  text: string;
  lang: string;
  url: string;
  published_at: string | null;
  beat_relevance: "central" | "relevant" | "marginal" | "off_beat" | null;
  engagement: {
    likes: number;
    reposts: number;
    replies: number;
    views: number;
  } | null;
  /** >1 when a numbered thread was collapsed into this row. */
  thread_parts: number;
  /** Same argument reposted in other languages, collapsed into this row. */
  variants: number;
  also_posted: number;
  quoted: { handle: string | null; text: string } | null;
  reply_to: string | null;
  /** Local path to the account's avatar, resolved in getDigest. Null falls back
   *  to a lettermark. Not in the published JSON - injected at load. */
  avatar?: string | null;
};

export type Story = {
  id: string;
  headline_en: string;
  summary_en: string;
  /** Null when triage could not run (no API key) - never a fabricated default. */
  topic: string | null;
  beat_relevance: "central" | "relevant" | "marginal" | "off_beat" | null;
  labelled: boolean;
  excluded: boolean;
  day_n: number;
  first_published: string | null;
  salience: number;
  components: Record<string, number>;
  alignments: Alignment[];
  image_url: string | null;
  articles: Article[];
  /** Optional: digests generated before the X layer existed have no field. */
  posts?: Post[];
};

export type Digest = {
  country: string;
  display_name: string;
  country_code: string;
  generated_at: string;
  digest_date: string;
  window_hours: number;
  stats: Record<string, number>;
  topics: Record<string, number>;
  junk_dropped?: Record<string, number>;
  source_health: { id: string; name: string; count: number }[];
  stories: Story[];
  /** Relevant posts that comment on nothing in today's news. */
  voices?: Post[];
};

export const COUNTRIES = [
  { slug: "morocco", name: "Morocco", flag: "🇲🇦" },
  { slug: "algeria", name: "Algeria", flag: "🇩🇿" },
  { slug: "tunisia", name: "Tunisia", flag: "🇹🇳" },
  { slug: "iraq", name: "Iraq", flag: "🇮🇶" },
];

const DATA_DIR = path.join(process.cwd(), "data");

export function getDigest(country: string): Digest | null {
  const file = path.join(DATA_DIR, `${country}.json`);
  if (!fs.existsSync(file)) return null;
  const digest = JSON.parse(fs.readFileSync(file, "utf8")) as Digest;

  // Resolve each post's avatar here, on the server, where the manifest lives.
  // VoiceRow is a client component (it toggles the post text open), so it
  // cannot read the filesystem itself - the path has to arrive as data.
  const attach = (p: Post) => {
    p.avatar = avatarFor(p.handle);
  };
  for (const story of digest.stories) (story.posts ?? []).forEach(attach);
  (digest.voices ?? []).forEach(attach);
  return digest;
}

export function availableCountries(): string[] {
  if (!fs.existsSync(DATA_DIR)) return [];
  return fs
    .readdirSync(DATA_DIR)
    .filter((f) => f.endsWith(".json"))
    .map((f) => f.replace(/\.json$/, ""));
}

export function outletCount(story: Story): number {
  // Newsrooms, not feeds: Hespress's Arabic and French editions are one
  // outlet's judgement, and counting them twice inflated every cluster.
  return new Set(story.articles.map((a) => a.newsroom ?? a.source_name)).size;
}

/** How on-beat a story is, as a sort tier. central > relevant > marginal, with
 *  an unlabelled story treated as marginal so a degraded run still orders by
 *  salience within the tail. off_beat never reaches here (it is excluded). */
const BEAT_RANK: Record<string, number> = {
  central: 3,
  relevant: 2,
  marginal: 1,
  off_beat: 0,
};
function beatRank(s: Story): number {
  return BEAT_RANK[s.beat_relevance ?? "marginal"] ?? 1;
}

/** Ranked view: hybrid ordering — beat tier first, salience within.
 *
 *  The purpose is "what is this country arguing about", so the on-beat judgement
 *  leads: every `central` story sits above every `relevant`, above every
 *  `marginal`. Sorting by outlet count first answered a different question -
 *  "what did many outlets repeat" - and put a marginal royal commemoration
 *  above a central story on the day's actual argument.
 *
 *  WITHIN a tier, outlet count decides, so breadth of coverage plainly counts -
 *  a central story two papers ran sits above a central story one paper ran -
 *  with salience only breaking a tie between equal outlet counts. (Sorting the
 *  tier by salience instead let recency float a fresh single-outlet story over
 *  a better-covered one, which read as broken.) The tier gate is what stops a
 *  heavily-repeated marginal item from crowding out the beat.
 */
export function rankedStories(digest: Digest, limit = 10): Story[] {
  return digest.stories
    .filter((s) => !s.excluded)
    .sort(
      (a, b) =>
        beatRank(b) - beatRank(a) ||
        outletCount(b) - outletCount(a) ||
        b.salience - a.salience,
    )
    .slice(0, limit);
}

/** IPTC topics in reading order, with the labels she actually wants to see.
 *
 *  Ordered by how central each area is to her beat rather than alphabetically,
 *  so the sections she reads first come first. Anything not listed falls into
 *  "Other" at the end; `off_beat` stories bypass this entirely and go to their
 *  own collapsed group.
 */
export const TOPIC_ORDER: { key: string; label: string }[] = [
  { key: "politics", label: "Politics" },
  { key: "economy, business and finance", label: "Economy & business" },
  { key: "crime, law and justice", label: "Crime, law & justice" },
  { key: "labour", label: "Labour" },
  { key: "education", label: "Education" },
  { key: "society", label: "Society" },
  { key: "health", label: "Health" },
  { key: "environment", label: "Environment" },
  { key: "disaster, accident and emergency incident", label: "Disaster & accident" },
  { key: "conflict, war and peace", label: "Conflict & peace" },
  { key: "religion", label: "Religion" },
  { key: "science and technology", label: "Science & technology" },
  { key: "arts, culture, entertainment and media", label: "Culture & media" },
  { key: "human interest", label: "Human interest" },
  { key: "sport", label: "Sport" },
  { key: "lifestyle and leisure", label: "Lifestyle" },
  { key: "weather", label: "Weather" },
];

export type TopicGroup = { key: string; label: string; stories: Story[] };

/** Every story grouped by topic, for the completeness backstop.
 *
 *  One row per STORY, not per article: the flat version listed all 214 article
 *  rows, so a story carried by 12 outlets appeared 12 times and the list read
 *  as noise. Stories judged not relevant are returned separately so they can be
 *  collapsed without being dropped - this view's whole job is that nothing
 *  disappears, our own misjudgements included.
 */
export function groupedHeadlines(digest: Digest): {
  groups: TopicGroup[];
  offBeat: Story[];
} {
  const newest = (s: Story) =>
    s.articles.reduce((max, a) => {
      const t = a.published_at ? Date.parse(a.published_at) : 0;
      return Number.isNaN(t) ? max : Math.max(max, t);
    }, 0);
  const byRecency = (a: Story, b: Story) => newest(b) - newest(a);

  const offBeat = digest.stories
    .filter((s) => s.beat_relevance === "off_beat")
    .sort(byRecency);
  const rest = digest.stories.filter((s) => s.beat_relevance !== "off_beat");

  const buckets = new Map<string, Story[]>();
  for (const s of rest) {
    const key = s.topic && TOPIC_ORDER.some((t) => t.key === s.topic)
      ? s.topic
      : "__other";
    (buckets.get(key) ?? buckets.set(key, []).get(key)!).push(s);
  }

  const groups: TopicGroup[] = [];
  for (const { key, label } of TOPIC_ORDER) {
    const stories = buckets.get(key);
    if (stories?.length) groups.push({ key, label, stories: stories.sort(byRecency) });
  }
  const other = buckets.get("__other");
  if (other?.length) {
    groups.push({ key: "__other", label: "Other", stories: other.sort(byRecency) });
  }
  return { groups, offBeat };
}

/** Which day the story is from, in plain words.
 *
 *  Replaces a "day 2" badge, which nobody can read: it was a rolling 24-hour
 *  count, so it covered both 2am this morning and 40 hours ago.
 *
 *  Dated by the story's NEWEST report - "how current is this" - in calendar
 *  days, because "yesterday" is a calendar word. Note that most stories in a
 *  given run legitimately say "yesterday": the digest builds at 03:30 UTC, so
 *  today has barely started and yesterday's news is the digest. That repetition
 *  is accurate, which is why this renders as muted text rather than as a badge -
 *  the bordered badges are reserved for the signals that actually discriminate
 *  between stories.
 */
export function dayLabel(story: Story, digestDate: string): string | null {
  const stamps = story.articles
    .map((a) => a.published_at)
    .filter((t): t is string => !!t)
    .map((t) => new Date(t))
    .filter((d) => !Number.isNaN(d.getTime()));
  if (stamps.length === 0) return null;

  const startOfDay = (d: Date) =>
    Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
  const newest = new Date(Math.max(...stamps.map((d) => d.getTime())));
  const digest = new Date(`${digestDate}T00:00:00Z`);

  const days = Math.round(
    (startOfDay(digest) - startOfDay(newest)) / 86_400_000,
  );
  if (days <= 0) return "today";
  if (days === 1) return "yesterday";
  if (days === 2) return "day before yesterday";
  return newest.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  });
}

/** Outlet logos, fetched at build time by pipeline/fetch_logos.py. Absent means
 *  we could only find a blurry 16px icon, and a lettermark reads better. */
let logoCache: Record<string, string> | null = null;
export function logoFor(sourceName: string): string | null {
  if (logoCache === null) {
    const file = path.join(process.cwd(), "public", "logos", "manifest.json");
    logoCache = fs.existsSync(file)
      ? (JSON.parse(fs.readFileSync(file, "utf8")) as Record<string, string>)
      : {};
  }
  const name = logoCache[sourceName];
  return name ? `/logos/${name}` : null;
}

/** X account avatars, fetched at build time by pipeline/fetch_avatars.py and
 *  stored locally for the same privacy reason as the logos: the reader's
 *  browser talks to us, never to pbs.twimg.com. Keyed by handle, case-folded so
 *  a config using @Lahcenhaddad and a post carrying "lahcenhaddad" both hit. */
let avatarCache: Record<string, string> | null = null;
export function avatarFor(handle: string): string | null {
  if (avatarCache === null) {
    const file = path.join(process.cwd(), "public", "avatars", "manifest.json");
    const raw: Record<string, string> = fs.existsSync(file)
      ? (JSON.parse(fs.readFileSync(file, "utf8")) as Record<string, string>)
      : {};
    avatarCache = {};
    for (const [k, v] of Object.entries(raw)) avatarCache[k.toLowerCase()] = v;
  }
  const name = avatarCache[handle.toLowerCase()];
  return name ? `/avatars/${name}` : null;
}



/** Normalised entropy over the alignment mix — low means one camp is talking
 *  (an announcement), high means the coverage is genuinely contested. */
export function alignmentSpread(story: Story): number {
  const counts = new Map<string, number>();
  const seen = new Set<string>();
  for (const a of story.articles) {
    if (seen.has(a.source_name)) continue;
    seen.add(a.source_name);
    counts.set(a.alignment, (counts.get(a.alignment) ?? 0) + 1);
  }
  if (counts.size < 2) return 0;
  const total = [...counts.values()].reduce((a, b) => a + b, 0);
  const h = [...counts.values()].reduce((acc, c) => {
    const p = c / total;
    return acc - p * Math.log2(p);
  }, 0);
  return h / Math.log2(Math.min(counts.size, 5));
}
