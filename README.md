# Maghreb & Iraq — daily digest

A daily digest of **domestic affairs and public discourse** in Morocco, Algeria,
Tunisia and Iraq. One question per country: *what is this country arguing about
today.*

Morocco is the pilot. The pipeline is per-country by design, so each additional
country is a config file.

## How it works

```
GitHub Actions (cron 03:30 UTC)
  fetch → gate → junk filter → enrich → cluster → score → label → merge → publish
                                                                            ↓
                                                    web/data/<country>.json  (committed)
                                                                            ↓
                                                    Next.js on Vercel (redeploys on commit)
```

The digest is a **frozen JSON snapshot**, not a page. The website renders it; an
email renderer can later render the same file. That is what keeps email cheap.

## Running it

```bash
pip install -r pipeline/requirements.txt
python pipeline/run.py morocco --window 48        # full run
python pipeline/run.py morocco --no-enrich        # fast, skips page fetches

cd web && npm install && npm run dev
```

`ANTHROPIC_API_KEY` is optional but does a lot — see *What the key unlocks*.

---

## Relevance is handled at intake, not by filtering text

The curated source list is the real filter. Where an outlet exposes structure,
we narrow the intake instead of filtering afterwards:

| Outlet | Mechanism |
|---|---|
| Hespress AR/FR | **per-section feeds** — politique, economie, societe, regions, faits-divers |
| Le360 | section is in the URL path; allowlist applied structurally |
| TelQuel | `<category>` tags in the feed |
| L'Économiste | Google News (it put Cloudflare up mid-development); the beat heuristic sinks its culture and sport |

Hespress section feeds carry 10–12 items *each*, against 10 for the whole mixed
feed — so this both drops sport and roughly triples relevant volume
(`hespress_ar` went 12 → 46).

**Why not keyword filters.** Measured on a real Morocco day, they misfire badly
in these languages. حفل means both "party" and "ceremony", so the King's
allegiance ceremony — the biggest political story that day — scored as
entertainment. "recettes" is both "recipes" and "revenues", so tourism revenue
data scored as lifestyle. "Ciné Atlas en redressement judiciaire" is a company
entering receivership, not a film story.

`src/quality.py` does filter on text, but only for **feed artefacts**, never
topics: daily weather templates, broadcaster programme grids, and the section
and pagination pages Google News indexes alongside real SNRT articles. Every
pattern was verified at 100% precision on a 302-article sample. An early version
used `re.I` and swallowed two real TelQuel headlines, which is why the TV rule is
case-sensitive.

## Clustering

Follows the TDT literature (Miranda et al., EMNLP 2018; Linger & Hajblum 2020):
**sparse TF-IDF, not dense embeddings**, because an *event* is individuated by
its named entities, while dense embeddings capture topical similarity and would
merge two unrelated protests.

The edge threshold is **two-tier**, split on whether a pair spans different
outlets (0.22 cross, 0.40 same). The band between them holds both genuine
cross-outlet matches and spurious same-outlet ones — a paper's portrait series
sharing a title template. Outlet identity separates them: an event is what
several outlets independently decide to cover.

**Cross-lingual is the largest remaining gap.** Arabic and French clusters of one
event never merge in stage 1, because sparse features share no vocabulary across
scripts. Three offline bridges were built and measured, then rejected:

| Approach | Result |
|---|---|
| Latin script inside Arabic titles | 3/43, all branding |
| Shared numerals | 1 match, a false positive |
| Consonant-skeleton transliteration | ~25% precision — merged a Trump telegram with an unrelated Gaza story |

A wrong merge invents a connection between unrelated events, which is worse for
a researcher than showing a story twice. So the bridge is the English headline
the labeller already writes (`merge_by_english`): real translation rather than a
phonetic guess, free, and it runs in one language so ordinary TF-IDF applies.

## Ranking

`attention_mass` (distinct outlets, log-damped, so a wire pickup doesn't
inflate) + `recency` + `beat_affinity`. Components are stored separately so
weights are re-tunable without re-running the pipeline.

Then **MMR diversification**. Throne Day fragmented into five legitimately
distinct sub-events and took five of the top thirteen slots. Merging them would
be wrong; crowding out the rest of the country's news is also wrong.

`corroboration_only` sources (Google-News-only outlets) may join a story and add
attention mass, but a cluster made *only* of them never reaches the ranked view.
Google News exposes no section metadata, so their sport and foreign copy cannot
be filtered structurally — and anything a state broadcaster reports that matters
is also carried by an outlet we can filter and enrich.

## What the API key unlocks

Without `ANTHROPIC_API_KEY` the digest still publishes, but three things are off:

1. **English headlines and summaries** — stories fall back to the lead
   article's original-language headline.
2. **IPTC topic filtering** — the designed mechanism for removing sport and
   entertainment that intake filters can't reach (notably SNRT's).
3. **Cross-lingual merging** — see above.

Labelling uses Haiku 4.5 on the top 60 stories by pre-LLM score: ~$0.06 per
country per day.

## Performance

Fetch ~4s. Enrichment is bounded by a **wall-clock deadline** — it only adds body
text and images on top of the feed, so a slow publisher must never hold up the
digest; anything unenriched keeps its feed-level data and the run reports how
many. Both CI jobs also carry `timeout-minutes`.

**Politeness is structural, not lock-based.** Each host gets `PER_HOST` tasks
that walk their own slice sequentially. The first version used a per-host
semaphore over a shared pool, and a `faulthandler` stack dump of a stuck run
showed why that was wrong: 8 of 12 workers were parked in `threading.acquire`
while only 3 were doing network I/O. It also defeated the deadline — a thread
blocked on `acquire` cannot be cancelled, so the pool never drained.

**Honest status:** enrichment wall-clock on a laptop still runs longer than the
deadline nominally allows, and the cause is not yet isolated. Four hypotheses
were measured and rejected: `trafilatura` (0.02s on 72KB), the `og:meta` regexes
(0.00s even on 431KB pages), charset detection (headers declare utf-8), and
orphaned processes from earlier test runs. The lock contention above was real and
is fixed, but it was not the whole story.

This is a wall-clock inefficiency, not a correctness problem: the digest is
written correctly, unenriched items degrade to feed-level data, and the cron has
completed successfully every day since 2 Aug. Worth another look with a sampling
profiler.

The Google News URL resolver is **self-disabling**: Google removed the publisher
URL from the article page (the `data-n-a-sg` markers are gone and no non-Google
URL survives in the payload; consent cookies don't help), so it probes three
times and switches off, saving ~114 dead round trips per run.

## To do

**Editorial line.** Each outlet can be tagged with where it sits politically
(state / palace-close / independent / critical / diaspora). That enables the
entropy of the editorial-line mix covering a story, which separates an
*announcement* (one camp talking) from an *argument* (several camps engaged).
**Switched off in this version**: tags are still in `config/*.yml` and the signal
is still computed, but weighted 0 and hidden. It is only as good as the tags, and
the current ones are an outsider's guess. Turning it on means sourcing them from
someone who knows these outlets, then changing one weight in `score.py`.

**Other open items**
- English summaries: possibly redundant once the story headline is in English.
  Worth deciding after seeing one real labelled day.
- Burst scoring: inactive until there is enough history for a per-country baseline.
- Cluster-merge weights are cold-start guesses, not fitted.
- MAP is disabled — Cloudflare-blocked and barely indexed by Google News.
