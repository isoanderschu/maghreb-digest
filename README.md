# Maghreb & Iraq — daily digest

A daily digest of **domestic affairs and public discourse** in Morocco, Algeria,
Tunisia and Iraq. Built to answer one question per country: *what is this
country arguing about today.*

Morocco is the pilot; the pipeline is per-country by design, so each additional
country is a config file.

## How it works

```
GitHub Actions (cron)
  fetch → gate → enrich → cluster → score → label → publish
                                                      ↓
                                        web/data/<country>.json   (committed)
                                                      ↓
                                        Next.js on Vercel (redeploys on commit)
```

The digest is a **frozen JSON snapshot**, not a page. The website renders it;
an email renderer can later render the same file. That is what keeps email
cheap to add.

## Layout

| Path | What |
|---|---|
| `pipeline/config/<country>.yml` | Sources, alignments, URL exclusions |
| `pipeline/src/fetch.py` | Adapters: `rss`, `sitemap_news`, `sitemap_index`, `gnews` |
| `pipeline/src/enrich.py` | Article-page fetch → title, description, image, body |
| `pipeline/src/cluster.py` | TF-IDF similarity graph → Louvain communities |
| `pipeline/src/score.py` | Salience components, stored separately |
| `pipeline/src/label.py` | Claude: English headline + summary, IPTC topic, beat score |
| `web/` | Next.js reader |

## Running it

```bash
pip install -r pipeline/requirements.txt
python pipeline/run.py morocco --window 36          # full run
python pipeline/run.py morocco --no-enrich          # fast, skips page fetches

cd web && npm install && npm run dev
```

`ANTHROPIC_API_KEY` is optional. Without it the pipeline still publishes —
stories fall back to their lead headline with no English summary.

## Design notes

**Clustering** follows the TDT literature (Miranda et al., EMNLP 2018; Linger &
Hajblum 2020): sparse TF-IDF rather than dense embeddings, because an *event* is
individuated by its named entities and dense embeddings capture topical
similarity, which would merge two unrelated protests.

The edge threshold is **two-tier**, split on whether a pair spans different
outlets. Measured on real data, the band between the two values holds both
genuine cross-outlet matches and spurious same-outlet ones (a paper's portrait
series sharing a title template). Outlet identity separates them: an event is
what multiple outlets independently decide to cover.

**Ranking** is attention mass over *distinct outlets* (not articles, so a wire
pickup doesn't inflate), alignment entropy, recency, and LLM beat-relevance.
Components are stored separately so weights are re-tunable without re-running
the pipeline. Burst detection is stubbed until enough history exists to define a
per-country baseline — it reports 0 rather than being approximated.

**Nothing is filtered on content at ingest.** The curated source list is the
real filter; the URL pre-filter is structural only (`/sport/`, `/horoscope/`)
and logs what it drops. Topic exclusion happens at render, so a
misclassification is recoverable.

## Known gaps

- Burst scoring inactive (needs weeks of per-country volume history).
- Cross-lingual linking is wired but inert — needs a multilingual embedding key,
  so Arabic and French clusters of the same event currently stay separate.
- Cluster-merge weights are cold-start guesses, not fitted.

## To do

**Editorial line.** Each outlet can be tagged with where it sits politically
(state / palace-close / independent / critical / diaspora). That enables a real
measurement: the entropy of the editorial-line mix covering a story separates an
*announcement* (one camp talking) from an *argument* (several camps engaged) —
the thing no commercial product computes.

It is **switched off in this version**: the tags are still in `config/*.yml` and
the signal is still computed, but it is weighted 0 and hidden in the UI. The
measurement is only as good as the tags, and the current ones are an outsider's
guess. Turning it on means sourcing the tags from someone who knows these
outlets, then changing one weight in `pipeline/src/score.py`.

**Other open items**
- English summaries: currently one per story. Possibly redundant once the story
  headline is in English — worth deciding before wiring the API key.
- Burst scoring, cross-lingual linking, fitted merge weights (above).
