import fs from "node:fs";
import path from "node:path";

export {
  ALIGNMENT_LABEL,
  lettermark,
  relativeTime,
  type Alignment,
} from "@/lib/format";
import { shortDate, type Alignment } from "@/lib/format";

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
  /** The same newsroom's copy in another language, removed upstream as a
   *  straight translation (pipeline/src/transgate.py). Linked, not an outlet. */
  translations?: { url: string; title: string; lang: string }[];
};

/** A post by a named public figure, shown as commentary on a story.
 *
 *  Never a story in its own right: on the Morocco and Algeria account lists,
 *  measured over a week, no post carried an event the outlets did not already
 *  have. `also_posted` is how many further posts that account made today which
 *  the per-author caps kept off the page — surfaced rather than hidden, because
 *  "this person said this once" and "…fifteen times" are different facts. */
export type PostCopy = {
  id: string;
  url: string | null;
  text: string;
  lang?: string | null;
  published_at?: string | null;
  /** A translated thread's own parts. */
  parts?: PostCopy[];
};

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
  /** Every part of that thread, each with its own text and link. */
  parts?: PostCopy[];
  /** Other-language (or near-identical) copies collapsed into this row, each
   *  with its own text. A bare count in digests built before 2026-09-26. */
  variants: PostCopy[] | number;
  /** Pre-2026-09-26 digests only: posts hidden by the old caps. */
  also_posted?: number;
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
  /** The running order, decided in the pipeline. One entry per running story:
   *  its lead first, then the other members of the same continuing story.
   *  Optional because digests published before the overview pass have none. */
  overview_order?: OverviewEntry[];
  /** Relevant posts that comment on nothing in today's news. */
  voices?: Post[];
  /** Longer-form analysis (Jeune Afrique), last 10 days, newest first.
   *  Absent for countries without a research source. */
  research?: ResearchItem[];
  /** How many days back the research section reaches (10 Morocco, 15
   *  Algeria and Tunisia). */
  research_days?: number | null;
};

export type ResearchItem = {
  id: string;
  source: string;
  url: string;
  title: string;
  summary: string;
  published_at: string;
  /** "Analysis", "Explainer", "Background", "Interview", "News (AFP)"... */
  type: string | null;
  free: boolean;
};

export type OverviewEntry = {
  /** Name of the running story ("Ceuta migration crisis"), empty for a one-off. */
  label: string;
  lead_id: string;
  member_ids: string[];
  /** The ranker's own one-clause reason, for debugging the order. */
  why: string;
};

/** One entry, resolved to stories. */
export type OverviewItem = {
  label: string;
  lead: Story;
  related: Story[];
  why: string;
};

export const COUNTRIES = [
  { slug: "morocco", name: "Morocco", flag: "🇲🇦" },
  { slug: "algeria", name: "Algeria", flag: "🇩🇿" },
  { slug: "tunisia", name: "Tunisia", flag: "🇹🇳" },
  { slug: "iraq", name: "Iraq", flag: "🇮🇶" },
];

const DATA_DIR = path.join(process.cwd(), "data");

/** A relevance label the summariser appended after the last sentence
 *  ("… in Tamaghza. Central"). */
const LABEL_TAIL = /(?<=[.!?])\s*[([]?(central|relevant|marginal|off[_ -]?beat)[)\]]?\.?\s*$/i;

/** Every link and picture in a digest comes from a scraped feed or the X API.
 *  React already refuses javascript: links, but nothing else stops a data:,
 *  file: or other non-web URL from reaching the page, so a value that is not
 *  http(s) is replaced while the file is parsed: a link becomes "#", a
 *  picture becomes null (the card then shows the outlet's logo). */
const WEB_URL = /^https?:\/\//i;
function keepWebLinks(key: string, value: unknown): unknown {
  if (typeof value !== "string" || WEB_URL.test(value)) return value;
  if (key === "url") return "#";
  if (key === "image_url") return null;
  return value;
}

export function getDigest(country: string): Digest | null {
  // The slug comes from the URL; only known countries map to a file.
  if (!COUNTRIES.some((c) => c.slug === country)) return null;
  const file = path.join(DATA_DIR, `${country}.json`);
  if (!fs.existsSync(file)) return null;
  const digest = JSON.parse(fs.readFileSync(file, "utf8"), keepWebLinks) as Digest;

  // Resolve each post's avatar here, on the server, where the manifest lives.
  // VoiceRow is a client component (it toggles the post text open), so it
  // cannot read the filesystem itself - the path has to arrive as data.
  const attach = (p: Post) => {
    p.avatar = avatarFor(p.handle);
  };
  for (const story of digest.stories) (story.posts ?? []).forEach(attach);
  (digest.voices ?? []).forEach(attach);
  // Same guard as label.strip_label_words, for JSON built before it existed:
  // she never sees the pipeline's relevance labels.
  for (const story of digest.stories) {
    if (story.summary_en) story.summary_en = story.summary_en.replace(LABEL_TAIL, "").trimEnd();
  }
  return digest;
}

/** Countries with a built digest.
 *
 *  Cross-checked against COUNTRIES rather than trusting the directory listing.
 *  This drives generateStaticParams, so ANY .json dropped into web/data became a
 *  route: adding labelset.json made Next try to prerender /labelset as a
 *  country, which died on `digest.source_health.map` and failed the deploy. A
 *  data directory is not a route table, and one stray file should not be able to
 *  break the build.
 */
export function availableCountries(): string[] {
  if (!fs.existsSync(DATA_DIR)) return [];
  const known = new Set(COUNTRIES.map((c) => c.slug));
  return fs
    .readdirSync(DATA_DIR)
    .filter((f) => f.endsWith(".json"))
    .map((f) => f.replace(/\.json$/, ""))
    .filter((slug) => known.has(slug));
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

/** How close a topic sits to the beat: domestic politics and institutions.
 *
 *  The beat level says whether a story belongs; this says what KIND of story it
 *  is. Both are needed. A heatwave alert and a chicken-price intervention can
 *  each be judged "worth her time", but neither is what a political scientist
 *  opens the page for, and on a thin day they were leading it. */
const TOPIC_WEIGHT: Record<string, number> = {
  politics: 1.0,
  // Stability and the economy are the reader's next two priorities after
  // politics. Crime sits BELOW them despite containing her best stories
  // (press-freedom cases, deaths in custody): those already arrive as
  // `central` on the beat level, whereas the crime topic as a whole is what
  // floods the page with seizures, thefts and single arrests - six of
  // Algeria's top fourteen on 2026-08-22.
  "conflict, war and peace": 0.9,
  "economy, business and finance": 0.9,
  labour: 0.85,
  "crime, law and justice": 0.7,
  education: 0.7,
  society: 0.65,
  religion: 0.6,
  environment: 0.55,
  health: 0.5,
  "disaster, accident and emergency incident": 0.5,
  "science and technology": 0.45,
  "arts, culture, entertainment and media": 0.45,
  "human interest": 0.3,
  "lifestyle and leisure": 0.25,
  weather: 0.2,
  sport: 0.2,
};
function topicWeight(s: Story): number {
  return TOPIC_WEIGHT[s.topic ?? ""] ?? 0.55;
}

/** Corroboration: how much independent coverage the story has.
 *
 *  Damped, not linear - the step from one outlet to two is the meaningful one
 *  (somebody else thought it mattered), and beyond that it mostly measures how
 *  wire-friendly the item was. A single-outlet story is deliberately held back:
 *  either the merge failed, or nobody else judged it worth running. */
function corroboration(s: Story): number {
  return Math.log2(1 + outletCount(s)) / Math.log2(5); // 1->0.43, 2->0.68, 4->1.0
}

/** Words that individuate a story, for the redundancy penalty below. */
const STOP = new Set(
  ("the a an of in on at and or to for from with by is are was were after over "
   + "up down new says say said calls call after amid its his her their").split(" "),
);
function keyTerms(s: Story): Set<string> {
  return new Set(
    (s.headline_en || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter((w) => w.length > 3 && !STOP.has(w)),
  );
}
function overlap(a: Set<string>, b: Set<string>): number {
  if (!a.size || !b.size) return 0;
  let shared = 0;
  for (const t of a) if (b.has(t)) shared++;
  return shared / Math.min(a.size, b.size);
}

/** Ranked view: relevance-weighted, then diversified.
 *
 *  Three things decide the order, and the third is what stops one story
 *  dominating the page:
 *
 *  1. RELEVANCE. A composite of the beat level (does this belong), the topic
 *     (is it the kind of thing she opens the page for), corroboration (did
 *     anyone else run it) and the pipeline's own salience. Sorting by beat tier
 *     alone was too coarse once `central` covered a third of the corpus -
 *     everything above the fold was central, so the tier did no work and
 *     whatever happened to have two outlets led, chicken prices and heatwave
 *     alerts included.
 *
 *  2. CORROBORATION IS PART OF RELEVANCE, not the whole of it. A story only one
 *     outlet carried is damped - either the merge failed or nobody else thought
 *     it worth running - but not excluded, because a single paper breaking a
 *     torture-in-custody complaint is exactly what she wants.
 *
 *  3. DIVERSITY. Maximal Marginal Relevance: each pick is penalised by how much
 *     it repeats a story already chosen. The pipeline computes an MMR order too
 *     (score.diversify) but this layer re-sorted and threw it away, which is why
 *     one running story - the Ceuta crossings - could take four of the top
 *     fourteen slots with near-identical headlines. Sub-stories of one event are
 *     legitimately distinct, so they are pushed down rather than removed.
 */
/** The published running order, resolved to stories.
 *
 *  This layer no longer ranks. It used to: rankedStories() re-scored everything
 *  with its own weights and threw the pipeline's order away, which meant the
 *  saturated beat tier carried 0.40 here while the whole pipeline computation
 *  carried 0.15. The order is now decided once, in the pipeline, where the
 *  comparative ranker and the running-story grouping live.
 *
 *  Falls back to rankedStories() for digests published before overview_order
 *  existed, so old snapshots in git history still render.
 */
export function overview(digest: Digest, limit = 10): OverviewItem[] {
  const byId = new Map(digest.stories.map((s) => [s.id, s]));
  const entries = digest.overview_order ?? [];
  const items: OverviewItem[] = [];
  for (const e of entries) {
    const lead = byId.get(e.lead_id);
    if (!lead || lead.excluded) continue;
    items.push({
      label: e.label,
      lead,
      related: e.member_ids
        .filter((id) => id !== e.lead_id)
        .map((id) => byId.get(id))
        .filter((s): s is Story => !!s && !s.excluded),
      why: e.why,
    });
    if (items.length >= limit) break;
  }
  if (items.length) return items;
  return rankedStories(digest, limit).map((lead) => ({
    label: "",
    lead,
    related: [],
    why: "",
  }));
}

export function rankedStories(digest: Digest, limit = 10): Story[] {
  // EDITORIAL GATE. Only `central` and `relevant` are eligible for the overview.
  //
  // Previously anything not `off_beat` could appear, so `marginal` - which is
  // where routine bulletins, ceremonies, ordinary crime and accidents land -
  // competed for the front page and won it on a quiet day if enough outlets had
  // copied the same police or traffic bulletin. Nothing is lost: marginal
  // stories keep their place in All headlines, grouped by topic.
  //
  // An unlabelled story is admitted rather than hidden, because we have no
  // judgement on it and silently dropping it would be the one failure this
  // project refuses - but that path should now be rare, since a partial batch
  // is re-asked (see label._run_pass).
  const eligible = digest.stories.filter(
    (s) => !s.excluded && (beatRank(s) >= 2 || !s.beat_relevance),
  );
  // A thin day must still fill the page: fall back to the wider pool only if
  // the gate leaves too little to look at.
  const pool =
    eligible.length >= limit
      ? eligible
      : digest.stories.filter((s) => !s.excluded);

  const relevance = (s: Story) =>
    0.40 * (beatRank(s) / 3) +
    0.25 * topicWeight(s) +
    0.20 * corroboration(s) +
    0.15 * (s.salience ?? 0);

  const scored = pool
    .map((s) => ({ s, r: relevance(s), terms: keyTerms(s) }))
    .sort((a, b) => b.r - a.r);

  // Greedy MMR. lambda 0.72 keeps relevance dominant; the penalty only bites
  // when a candidate substantially repeats something already on the page.
  const LAMBDA = 0.72;
  const picked: typeof scored = [];
  const rest = [...scored];
  while (picked.length < limit && rest.length) {
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < rest.length; i++) {
      const redundancy = picked.reduce(
        (max, p) => Math.max(max, overlap(rest[i].terms, p.terms)),
        0,
      );
      const val = LAMBDA * rest[i].r - (1 - LAMBDA) * redundancy;
      if (val > bestVal) {
        bestVal = val;
        bestIdx = i;
      }
    }
    picked.push(rest.splice(bestIdx, 1)[0]);
  }
  return picked.map((p) => p.s);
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
  const rest = visibleStories(digest);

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
  if (days === 2) return "2d ago";
  return shortDate(newest);
}

/** The stories she can find on the page: everything except those judged
 *  off-topic. Every story count on the site uses this one set. */
export function visibleStories(digest: Digest): Story[] {
  return digest.stories.filter((s) => s.beat_relevance !== "off_beat");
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


/** One person's posts in the X section, newest first. */
export type XPerson = {
  handle: string;
  name: string;
  latest: string;
  rows: { post: Post; story: string | null }[];
};

/** Group posts by person: the person with the most recent post first, and
 *  each person's posts newest first. Every post appears exactly once. */
export function xPeople(rows: { post: Post; story: string | null }[]): XPerson[] {
  const time = (p: Post) => (p.published_at ? Date.parse(p.published_at) : 0);
  const byHandle = new Map<string, XPerson>();
  for (const row of rows) {
    const h = row.post.handle;
    const person =
      byHandle.get(h) ??
      byHandle
        .set(h, { handle: h, name: row.post.author_name ?? h, latest: "", rows: [] })
        .get(h)!;
    person.rows.push(row);
  }
  const people = [...byHandle.values()];
  for (const person of people) {
    person.rows.sort((a, b) => time(b.post) - time(a.post));
    person.latest = person.rows[0]?.post.published_at ?? "";
  }
  return people.sort((a, b) => Date.parse(b.latest || "0") - Date.parse(a.latest || "0"));
}
