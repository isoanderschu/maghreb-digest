# Maghreb & Iraq daily digest

A news page built for one reader: a political scientist who works on Morocco,
Algeria, Tunisia and Iraq. Every morning a pipeline reads about 40 news
outlets in Arabic, French and English and 37 X accounts, works out
which articles report the same event, and publishes one English page per
country with the 14 stories that matter most for her work. Every story links
to the original articles. The UI is kept very basic on purpose. 

Live: **https://maghreb-and-iraq-news-digest.vercel.app**

The morning run of 14 December 2026:

| | Morocco | Algeria | Tunisia | Iraq |
|---|---:|---:|---:|---:|
| Articles fetched | 121 | 317 | 264 | 412 |
| Articles kept after filtering | 75 | 214 | 126 | 235 |
| Stories after clustering and merging | 72 | 125 | 94 | 134 |
| Build time | 2.1 min | 2.5 min | 3.1 min | 7.6 min |
| Cost (models, Jev, X) | $0.02 | $0.03 | $0.03 | $0.07 |

All four countries together cost about 15 cents a day.

---

## The pipeline at a glance

```mermaid
flowchart TD
    T[Vercel cron, 06:00 Berlin] --> F
    subgraph Articles
    F[1 Fetch: RSS, sitemaps, WordPress API, Google News, X] --> G0[2 Free filters: URL patterns, non-article titles, duplicates]
    G0 --> E[3 Enrich: open each article page]
    E --> TG[4 Translation gate: same newsroom, two languages]
    TG --> J[5 Junk gate: Jev answers 18 yes/no questions per article]
    end
    subgraph Stories
    J --> C[6 Cluster within each language]
    C --> TR[7 Triage: English headline, topic, relevance - Qwen3-32B]
    TR --> M[8 Merge across languages: bge-m3 shortlist, Jev decides]
    M --> RH[9 New headline for merged stories, fold duplicate copies]
    RH --> S[10 English summaries for the top 16 - Qwen3-32B]
    end
    subgraph Page
    S --> X[11 X commentary: gloss - Qwen3-235B, attach - bge-m3 + Jev]
    X --> SC[12 Score and rank by salience]
    SC --> O[13 Front page: freshness rules, ranker picks 14 - Claude Haiku 4.5]
    O --> P[14 Publish JSON, commit, Vercel redeploys]
    end
```

The code follows the same order: [`pipeline/run.py`](pipeline/run.py) calls
the stages in [`pipeline/src/stages.py`](pipeline/src/stages.py) one after
another, one country at a time.

---

## Step by step

### 0. Trigger

A Vercel cron job ([`web/app/api/cron/digest`](web/app/api/cron/digest/route.ts))
starts the GitHub Actions workflow [`digest.yml`](.github/workflows/digest.yml)
at 06:00 Berlin time. GitHub's own schedule only runs as a backup, because it
started scheduled runs five to six hours late. Each country builds in its own
job, two at a time.

### 1. Fetch

Each country has a config file ([`pipeline/config/morocco.yml`](pipeline/config/morocco.yml)
and so on) that lists its outlets and how to reach each one. The window is the
last 36 hours.

| Method | Used for |
|---|---|
| `rss` | outlets with a working feed |
| `sitemap_news`, `sitemap_index` | outlets whose news sitemap is better than their feed |
| `wordpress_api` | WordPress sites, via their JSON API |
| `gnews` | outlets that block servers or have no usable feed, via Google News search per site |
| `x` | a news outlet that only works on X (Al Arabiya Iraq); its posts become articles |

Some outlets block anything that is not a browser. For those, a headless
Chromium ([`browser.py`](pipeline/src/browser.py)) fetches the page. If a
source fails, it is retried twice during the run
([`intake.py`](pipeline/src/intake.py)); if it still fails, yesterday's
articles from that source that are still inside the window are carried over,
and the source is flagged.

X posts of the commentary accounts are fetched in the same step
([`x_fetch.py`](pipeline/src/x_fetch.py)), but are only judged in step 11. For
each account, the pipeline reads the timeline and asks only for posts newer
than the ones it already has. The posts come from xdataapi.io, an unofficial
provider. Everything specific to it is in one file,
[`x_api.py`](pipeline/src/x_api.py), so that it can be replaced. It allows 30
timeline reads a minute; when the limit is reached, the build waits as long as
the provider says. The X fetch may take five minutes per country, then the
build goes on with the posts it has.

### 2. Free filters

Before anything costs money:

- **URL patterns**: sport sections, forums, photo galleries, prayer times. A
  pattern matches whole path segments, so `sport` does not fire inside
  `transport`.
- **Non-article titles**: weather forecasts, market bulletins, TV listings,
  index pages, titles too short to be an article
  ([`quality.py`](pipeline/src/quality.py)). Countries can add their own
  title rules, such as Iraq's daily dollar and gold prices.
- **Duplicates**: one row per URL.

### 3. Enrich

Each remaining article page is opened ([`enrich.py`](pipeline/src/enrich.py))
to read the description, the image, the publisher's section and the final URL
behind a Google News link. Every request has a hard byte and time limit, and
the whole step has a five-minute budget, so one slow site cannot hold up the
run. The URL filter runs again on the resolved URLs, and a section filter
drops what the publisher itself files under sport or culture.

### 4. Translation gate (Iraq)

Shafaq, 964 and Rudaw publish many reports in both Arabic and English. Without
this step, half of their English articles would appear twice
([`transgate.py`](pipeline/src/transgate.py)). Pairs are shortlisted by
multilingual embeddings (bge-m3) and confirmed by Jev with the question "are A
and B the same article?". The Arabic copy is not deleted: it is attached to
the English one as a link.

### 5. Junk gate

Jev is a model that answers yes/no questions with a calibrated probability
and writes no text. Each article is asked 18 narrow questions (20 in Iraq) from
[`pipeline/config/junk_questions.yml`](pipeline/config/junk_questions.yml):
is this weather, sport, an obituary, a promotion, a celebrity story, a
devotional text, and so on ([`junkgate.py`](pipeline/src/junkgate.py),
[`jev.py`](pipeline/src/jev.py)).

Most questions come in pairs: a question that flags the article, and an
"unless" that rescues it. Sport is removed *unless* the story says that public
money, a ministry, a party, an election or a stadium project is involved. An article is removed only when the first answer is at least 0.6
and the rescue is below 0.4. A failed call always keeps the article.

Each question is switched on per country, only after its drop lists were
reviewed. Answers are remembered across runs, so an article that was already
judged yesterday costs nothing today.

### 6. Cluster

Articles are grouped into stories within each language
([`cluster.py`](pipeline/src/cluster.py)): TF-IDF similarity between titles
and descriptions, a check that both share specific names, a time factor, and
Louvain community detection on the resulting graph. If two headlines name
different places ("earthquake in Peru" and "earthquake in Indonesia"), they
are never joined, however similar the wording.

### 7. Triage: translation and relevance

Every story, not just the top ones, goes to Qwen3-32B
([`label.py`](pipeline/src/label.py)), which writes:

- an **English headline**
- a **topic** (IPTC news codes)
- a **relevance level** for the reader: `central`, `relevant`, `marginal` or
  `off_beat`

All stories need this, because the next step matches stories on their English
headlines. If no model answers, the page still publishes with the original
headlines and says so.

### 8. Merge across languages

An Arabic and a French cluster about the same event are still two stories at
this point ([`jevmerge.py`](pipeline/src/jevmerge.py)):

1. bge-m3 embeds every English headline and shortlists the 10 nearest
   stories for each.
2. One Jev call per story asks, for each of the 10: "is this the same
   story?", with five written rules. For example, later updates and reactions
   join the event, and live blogs never join anything.
3. Pairs that score 0.85 or more are merged.
4. Iraq only: a running story told in many small pieces (a flight ban, the
   protests, the talks, the resumption) scores just under 0.85 between its
   pieces. There, a story also joins a bigger one at 0.80, but only when it
   matches that story's largest part directly, never through a chain of
   pairs.

Confirmed translation pairs from step 4 are always merged. If the merge API is
down, nothing else merges and the build continues.

### 9. New headline, fewer duplicates

A merged story starts with the headline of one of its parts, which is often
the narrowest one. So Qwen writes a new headline from a sample of titles
across all outlets in the story. Where one newsroom published the same article
in Arabic and French, only the French copy is kept.

### 10. Summaries

The 16 stories most likely to reach the front page get a two-sentence English
summary from Qwen3-32B. The long tail keeps only its English headline.

### 11. X commentary

The followed accounts are politicians, journalists and analysts
([`x_fetch.py`](pipeline/src/x_fetch.py), [`x_attach.py`](pipeline/src/x_attach.py)).

1. Replies to other people are dropped; threads are joined; the same post in
   two languages is kept once.
2. Qwen3-235B writes a one-sentence English gloss of each post and rates its
   relevance.
3. bge-m3 shortlists the 10 closest stories for each relevant post, and Jev
   decides which one it comments on (threshold 0.80). Posts that match no
   story are shown in their own section.

### 12. Score

Each story gets a salience score ([`score.py`](pipeline/src/score.py)):
40% how many outlets carry it, 40% its relevance level, 20% how recent it is.
A diversity step keeps one large event from filling the whole list.

### 13. Front page

The front page holds 14 stories ([`overview.py`](pipeline/src/overview.py)):

1. **Freshness** ([`freshness.py`](pipeline/src/freshness.py)): a story that
   was on yesterday's front page and has no new article since does not
   compete again. Neither does a story whose coverage is mostly older than 24
   hours and is carried by fewer than three newsrooms.
2. **Rank**: Claude Haiku 4.5 receives the `central` stories together with a
   written description of the reader's interests and orders them. On quiet
   days, `relevant` stories top up the list.
3. **Caps**: per-country limits apply, such as at most two Ceuta stories.

Before ranking, Qwen3-32B also sorts each candidate into formats such as
"routine figure", "market quote" or "proposal only". These verdicts are only
recorded in the build report for now: on two hand-marked days, removing them
would have cut 5 of 16 stories the reader needed to see.

### 14. Publish

The result is one JSON file per country, `web/data/<country>.json`. The
workflow commits the files, and Vercel rebuilds the site.

The site ([`web/`](web/), Next.js) only renders. It has four views per
country:

- **Overview**: the 14 stories with their X commentary
- **X**: every relevant post, grouped by person
- **Research**: longer analysis pieces from Jeune Afrique and the Al-Bayan
  Center, listed separately
- **All headlines**: every story of the day, by topic

---

## Which model decides what

| Step | Model | Why this one |
|---|---|---|
| Triage, summaries, re-headlines | Qwen3-32B (DeepInfra), falls back to Claude Haiku 4.5 | Runs on every story; 12 to 18 times cheaper per token than Haiku. Tested against Haiku: it kept every number in 16 Arabic headlines with figures. |
| X glosses | Qwen3-235B (DeepInfra) | On the same 14 posts it stated each author's position and who acted on whom, where 32B described the topic instead. |
| Front page ranking | Claude Haiku 4.5 | One call per country per day decides the page, so it gets the stronger model. |
| Junk, translation pairs, merging, X attachment | Jev (via Vercel AI Gateway) | Yes/no answers with probabilities that can be thresholded and audited. About 2,400 calls a day for 9 cents. |
| Shortlists | bge-m3 embeddings (DeepInfra) | Multilingual: an Arabic and a French text about the same event land close together. |

[`llm.py`](pipeline/src/llm.py) runs a chain of providers. If the first one
fails or returns nothing, the next one answers. Every run records tokens and
cost per model.

---

## Decisions, and what they were based on

- **No keyword filters on content.** "Recettes" means both recipes and tax
  revenues, and a story's subject does not decide whether it matters; its
  framing does. Filters work on URL structure and publisher sections. Content
  judgements go to a model, one narrow question at a time, and each question
  is switched on per country only after its drop list was reviewed.
- **Merging by Jev, not by an LLM batch.** Asked to judge merge candidates in
  batches, Qwen got 53% right. Jev, on the same day, made 26 correct merges,
  none wrong and 8 unclear. The 0.85 threshold comes from every candidate pair of two
  days, labelled by hand: at 0.85 or above, 96 to 100% were correct.
- **Triage is a shortlist, ranking is a separate step.** Asked about one story
  at a time, the labeller called 88 to 98 of about 300 stories `central`,
  where two annotators agreed on nine. A level that a third of all stories
  share cannot order a page, so a separate ranking step does.
- **Freshness rules.** In one measured week, 9 of the 14 top stories had
  broken more than 24 hours before the build, and about 5 had already been on
  the previous day's page. The window went from 48 to 36 hours, and the two
  rules in step 13 were added.
- **Every failure degrades, none stops the page.** If Jev refuses calls, a
  circuit breaker stops asking and the page publishes unfiltered. If X is
  down, three unreachable accounts in a row stop the X fetch, and posts from
  earlier runs that are still inside the window are shown. If Google News
  fails, sources are retried and then carried over. Each of these shows up in
  the alert email instead of an empty page.

---

## Operations

- **Alerts** ([`notify_run.py`](pipeline/notify_run.py)): an email when a
  build does not finish, Jev is down, Google News fails for several outlets, or
  X is down: the provider cannot be reached, has closed or refuses the key, the
  credit is used up, at least half of a country's accounts fail, or no account
  returns a post. It is sent right after the morning build.
- **X check** ([`check-x.yml`](.github/workflows/check-x.yml)): started by
  hand, reads every X account once and prints what came back. It builds and
  publishes nothing and costs about one X credit per post.
- **Freshness check** ([`web/app/api/cron/freshness`](web/app/api/cron/freshness/route.ts)):
  at 08:00 Berlin time, checks that every country page shows today's date.
- **Weekly report** ([`weekly_report.py`](pipeline/weekly_report.py)): every
  Saturday, an email with stories per day, when each run started, what it
  cost, alerts, failing sources and the credit left with each provider.
- **Traces**: each build uploads, as private CI artifacts, every Jev answer of
  the junk gate, every merge score, and every X attachment score, so a wrong
  decision can be traced to the exact answer that caused it.

---

## Repository

```
pipeline/
  run.py              one country's build, from fetch to snapshot
  src/stages.py       the stages, in the order run.py calls them
  src/                fetch, enrich, junkgate, jev, embed, cluster, label,
                      jevmerge, transgate, x_api, x_fetch, x_attach, score,
                      overview, freshness, research, llm, ...
  config/             one file per country: sources, X accounts, rules
  config/junk_questions.yml   the junk gate's questions and per-country approvals
  check_*.py          offline tests (no network, no cost), except
                      check_x_live.py, which reads X for real
  eval_*.py           measurement scripts behind the thresholds above
  fixtures/           saved days and hand labels the evals run on
web/                  Next.js site on Vercel; reads web/data/*.json
.github/workflows/    daily build, offline checks, X check, weekly report,
                      source audit
```

## Running it

```bash
pip install -r pipeline/requirements.txt
python3 pipeline/run.py morocco
```

The build needs `DEEPINFRA_API_KEY`, `ANTHROPIC_API_KEY`, `AI_GATEWAY_API_KEY`
(Jev) and `XDATAAPI_KEY` in the environment or a `.env` file at the repo
root. Without a key, that step is skipped and the build still finishes.

Offline tests, also run by CI on every change to `pipeline/`:

```bash
python3 pipeline/check_build.py      # whole build on two saved days, compared with the expected page
python3 pipeline/check_intake.py     # fetch retries and carry-over
python3 pipeline/check_x_outage.py   # X outages, rate limits, provider format and alert
```

`check_build.py` replaces every network and model call with fixed answers and
compares the published page with a recorded expectation. After an intended
change to the output, record the new expectation with `--update`.

Site:

```bash
cd web && npm install && npm run dev
```
