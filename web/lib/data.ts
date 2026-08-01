import fs from "node:fs";
import path from "node:path";

export type Article = {
  source_name: string;
  alignment: Alignment;
  title: string;
  url: string;
  lang: string;
  published_at: string | null;
  is_lead: boolean;
};

export type Story = {
  id: string;
  headline_en: string;
  summary_en: string;
  topic: string;
  is_press_freedom: boolean;
  labelled: boolean;
  excluded: boolean;
  day_n: number;
  salience: number;
  components: Record<string, number>;
  alignments: Alignment[];
  image_url: string | null;
  articles: Article[];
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
};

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
  return JSON.parse(fs.readFileSync(file, "utf8")) as Digest;
}

export function availableCountries(): string[] {
  if (!fs.existsSync(DATA_DIR)) return [];
  return fs
    .readdirSync(DATA_DIR)
    .filter((f) => f.endsWith(".json"))
    .map((f) => f.replace(/\.json$/, ""));
}

/** Ranked view: the ~10 stories worth 3-4 minutes of attention. */
export function rankedStories(digest: Digest, limit = 10): Story[] {
  return digest.stories.filter((s) => !s.excluded).slice(0, limit);
}

export function relativeTime(iso: string | null): string {
  if (!iso) return "";
  const hours = (Date.now() - new Date(iso).getTime()) / 3_600_000;
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  const days = Math.round(hours / 24);
  return `${days}d ago`;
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
