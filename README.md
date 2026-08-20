# Maghreb & Iraq — daily digest

A daily digest of **domestic affairs and public discourse** in Morocco, Algeria,
Tunisia and Iraq. One question per country: *what is this country arguing about
today.* Built for one reader: a political scientist who loses Factiva in autumn
2026.

**Status (2026-08-19):** Morocco, Algeria and Tunisia are live; Iraq is the one
country still unwritten. The nightly workflow is **enabled** and builds all
three at 03:30 UTC (`gh workflow disable digest.yml` to pause it). The X/Twitter
commentary layer is built and has run end to end, but **twitterapi.io is out of
credit**, so the digest currently publishes without it — see *X / Twitter*.

## How it works

```
GitHub Actions (cron 03:30 UTC, one matrix job per country)
  fetch → URL gate → junk filter → enrich → cluster
    → triage (LLM, ALL stories)        headline_en + beat level + IPTC topic
    → cross-language merge             TF-IDF on English headlines
        + LLM adjudication             borderline pairs, with original titles
    → newsroom dedup                   Hespress AR copy dropped if FR exists
    → x commentary                     posts triaged, then attached to stories
        + LLM adjudication             top-3 candidate stories per post
    → score → summarise (LLM, top 16) → publish
                                          ↓
                          web/data/<country>.json   (committed)
                                          ↓
                          Next.js on Vercel         (redeploys on commit)
```

The digest is a **frozen JSON snapshot**, not a page. The website renders it; an
email renderer can later render the same file.

## Running it

```bash
pip install -r pipeline/requirements.txt
python pipeline/run.py morocco --window 48        # full run
python pipeline/run.py algeria --no-enrich        # fast, skips page fetches

cd web && npm install && npm run dev
```

Keys live in a gitignored `.env` at the repo root (`ANTHROPIC_API_KEY`,
`TWITTERAPI_IO_KEY`); `run.py` loads it without overriding the environment, and
CI supplies both as repo secrets. `--no-x` skips the X layer and its spend.

Without a labelling key the digest still publishes, but degraded: no English
headlines or summaries, no relevance judgements (regex fallback in `beat.py`),
no cross-language merging, and no X commentary (posts are fetched but a post
that has not been relevance-judged is dropped rather than shown).

## Which model does the labelling

`pipeline/src/llm.py` puts one JSON-in/JSON-out call in front of every provider,
so switching is config, not code:

```bash
DIGEST_LLM=deepinfra,anthropic         # chain, tried in order
DIGEST_LLM_MODEL=Qwen/Qwen3-32B        # applies to the first provider only
```

Unset, it is `anthropic` — the original behaviour. In CI these are repo
*variables* (`DIGEST_LLM`, `DIGEST_LLM_MODEL`) plus `CEREBRAS_API_KEY` /
`DEEPINFRA_API_KEY` secrets.

**Why this exists.** Measured over one real day, the three countries need
~160,700 tokens across ~40 calls — ~$5.50/month on Haiku 4.5, versus ~$0.74/month
for Qwen3-32B on DeepInfra. (Cerebras's free trial is $5 of credit, not a
standing allowance — see below.) The work is
translating headlines and filling a fixed enum; the part that genuinely needs
care is **Arabic**, which is 34% of the corpus and 47% of Algeria's.

Two constraints the layer is built around:

- **Free tiers are rate-limited, and the pipeline has no pacing of its own.** It
  fires ~40 calls back to back, so `llm.py` token-buckets against the published
  limits instead of collecting 429s. On Cerebras's free trial the binding
  constraint is **requests**, not tokens: 5 RPM against 30,000 TPM means ~8
  minutes for a full three-country run, inside `run.py`'s 900-second watchdog.
  (Groq's 6,000 TPM would have meant 27 minutes and tripped it.)
- **A chain falls through on quota or error.** An exhausted allowance or an
  HTTP 402 continues on the next provider rather than publishing a digest with
  no English headlines.

**Provider figures come from the vendor's own rate-limit docs, not summaries.**
An earlier version of this file took Cerebras's numbers from third-party blog
posts and had two of them wrong — context 8,192 rather than 65,536, TPM 60,000
rather than 30,000 — which in turn produced a false constraint on `TRIAGE_BATCH`.

### What Cerebras actually serves

Its public endpoints carry **exactly two models**: `gpt-oss-120b` and
`gemma-4-31b` (65K context on the free trial, 131K on Developer). **Qwen and
Llama are not available on any self-serve tier**, despite appearing in
third-party catalogues — additional model families require Dedicated Endpoints.
The "free tier" is **$5 of trial credit**, not a standing daily allowance; the
1M TPD figure is a rate limit, not a grant. Developer starts at $10 and drops
the hourly/daily caps entirely (1M TPM / 1K RPM on gpt-oss-120b).

**Anthropic prompt caching does not help here** and is deliberately not used:
Haiku 4.5's minimum cacheable prefix is 4,096 tokens and the system prompt is
1,007, so it would never fire.

### Choosing a model

`pipeline/compare_models.py` (and the `compare-models.yml` workflow) measures
the thing that actually breaks. A weak Arabic translation does not read wrong —
it stops the Arabic and French clusters of one event from matching, so the
reader sees the story twice and its outlet count halves. Two metrics:

- **Agreement with the baseline, per language** — for every headline, is the
  candidate's English close enough to the current model's to merge the same way
  (TF-IDF cosine ≥ 0.42, the merger's own threshold)? Runs on all ~880 rows.
- **Recall on known cross-language pairs** — honest but small: the newsroom
  dedup drops Arabic copies *after* merging, so only 3–23 pairs per country
  survive in the published digest.

### Bake-off results, 2026-08-19

Run against 490 real clusters (Algeria + Morocco), Haiku as the baseline:

| model | labelled | AR agree | FR agree | $/M in | $/M out | est. $/mo |
|---|---|---|---|---|---|---|
| `claude-haiku-4-5` | 490/490 | baseline | baseline | 1.00 | 5.00 | 5.50 |
| `gemma-4-31b` (Cerebras) | 490/490 | **90%** | 96–97% | 0.99 | 1.49 | **3.02** |
| `gpt-oss-120b` (Cerebras) | 162/490 | 86–91% | 89–98% | 0.35 | 0.75 | 1.23 |

**`gpt-oss-120b` is unusable here.** It emits visible reasoning before the
answer, which consumes `max_tokens` — 67% of batches returned empty. Raising
`max_tokens` would work but reasoning is billed as output, so the cost advantage
over Gemma evaporates.

**Gemma is competitive on quality and twice beat Haiku**, correctly reading
خط موريس as the *Morice Line* (Haiku: "Mauritanian language line") and keeping
the "El País:" source attribution Haiku dropped. But it **hallucinated figures**
once in six sampled headlines — rendering "9 provinces" as "17 provinces and
heatwave across 6 provinces" — which the triage prompt explicitly forbids. That
is the risk to watch, not fluency.

At $3.02/month Gemma saves only 45% over Haiku, so Cerebras's per-token pricing
undercuts its own case. Qwen3-32B on DeepInfra ($0.23/$0.40 → ~$0.74/month) is
both cheaper and the stronger Arabic candidate, and is the next thing to test.

Arabic is **not** in Llama 3.3's supported-language list (English, German,
French, Italian, Portuguese, Hindi, Spanish, Thai), while Qwen3 leads Arabic
benchmarks in its class.

Label caches are keyed on the article-URL set **plus a hash of the prompt, the
schema and the active provider/model**, so a persistent story is not re-labelled
daily, while editing a prompt or switching model invalidates every cached
verdict rather than silently reusing the previous model's judgement.

`.github/workflows/probe.yml` answers one recurring question in one minute:
*what does this URL return from a GitHub runner?* Several publishers answer
residential IPs and wall datacenter ranges, which cannot be tested from a laptop.

---

## Sources

The authoritative record is `pipeline/config/<country>.yml` — every source
carries a comment saying what was probed, when, and why it is routed the way it
is. Summary as of 2026-08-13, articles per 48h window:

**Morocco (~220–360/48h):** Hespress AR+FR (per-section RSS; one `newsroom`),
Le360 (news sitemap), SNRT (direct RSS — it had one all along, 1,286-char
bodies; was wrongly on Google News), TelQuel + Aujourd'hui (RSS; low weekend
volume is real, not a bug), Yabiladi (Google News — its own RSS broke at
source), L'Économiste (WordPress sitemap index, `fallback_method: gnews`
because Cloudflare challenges runners intermittently), Medi1 (Google News;
~90% foreign video, triage sinks it). MAP: disabled, Cloudflare on every
endpoint.

**Algeria (~222/48h in CI):** Echorouk (news sitemap, 10× its RSS), El Khabar
AR+FR (one `newsroom` — Cloudflare 403s its homepage/feed/rss, but the Google
News sitemaps named in its robots.txt pass the wall, and so do article pages),
Le Quotidien d'Oran (RSS — the paper *moved* to `lequotidien-oran.dz`; the
`.com` is a dead hosting placeholder that made it look shut down), TSA
(WordPress REST API, 5× its RSS). El Watan: configured but **blocked from CI**
— a LiteSpeed invisible reCAPTCHA covers every path for datacenter IPs while
residential IPs get 50 posts; recovery needs a residential proxy or a fetch
from a home machine. APS: scrapable but publishes **no machine-readable date
anywhere**; left off rather than fabricate one. ENTV: no article archive.
Radio M: outlet gone, domain parked to spam; its sister title Maghreb Émergent
publishes ~1 item/48h of generic health copy — noise, not a substitute.

Hard-won fetch rules, all measured:
- **WordPress REST API beats RSS** where it exists (`wordpress_api` adapter):
  RSS caps at the WP default of 10 items; the API returns 100 with categories,
  excerpts and og:image. Category IDs resolve against the site's own taxonomy
  so the ordinary include/exclude/protect config applies unchanged.
- **News sitemaps beat everything else** for volume. `sitemap_news` also
  accepts the El Khabar shape (no `<news:news>` block — falls back to
  `<lastmod>`, title filled by enrichment from og:title).
- **Google News is a last resort**: title-only, links no longer resolve to the
  publisher, and one article can appear under two URLs (deduped at publish by
  outlet+title).
- **A zero-item source explains itself** in the run log (`_diagnose`): HTTP
  status, unreachable-host reason, or a recognised captcha marker. Silent
  zeros hid two real regressions for days.
- Article **language comes from the title's script**, not the source config —
  Echorouk mixes ar/fr/en under one feed.
- Titles are entity-unescaped (`L&#039;Economiste` was reaching the reader).

## Relevance: intake structure first, LLM judgement second, never keywords

Where an outlet exposes structure (section feeds, URL sections, categories),
irrelevant sections are never fetched, with **inclusion checked before
exclusion** for every source. Where it doesn't, triage judges relevance.

**No topic-keyword filters, ever.** Measured misfires: حفل is both "party" and
"ceremony" (scored the King's allegiance ceremony as entertainment); "recettes"
is recipes and revenues; a migration keyword list demoted the week's dominant
domestic story (unaccompanied minors returned from Ceuta under royal
instructions) for containing the word "migrants".

`quality.py` filters only **feed artefacts** (weather templates, market
bulletins, TV grids, pagination pages), never topics. Video is deliberately not
filtered: Medi1 is video-only, and the actual problem was foreign wire content,
which is a relevance judgement.

## The labelling cascade (Haiku 4.5, schema-enforced)

- **Triage — every story, titles only.** English headline (a *translation* of
  the lead title, standard Latin place names), a beat level, an IPTC topic.
  Ordinal levels (`central / relevant / marginal / off_beat`), not a 0–10
  score — fine-grained labels beat numeric scores for pointwise relevance
  (Zhuang et al., NAACL 2024). Only `off_beat` hides a story from the ranked
  view; nothing ever leaves All headlines. There is **no excluded-topic list**:
  a match report is off_beat, World Cup 2030 expropriations are central.
  Foreign news is off_beat only when the country appears as neither actor,
  party nor subject. Morocco's own foreign relations are always in scope.
- **Summaries — top 16 by salience.** ≤2 sentences, ≤240 chars, empty rather
  than padded.
- **Adjudication — borderline merge pairs.** See below.

Triaging *everything* is load-bearing: the English headlines are what
cross-language merging matches on. When only the top 24 were labelled, 80% of
stories could never merge, and 5 of 8 same-event AR/FR pairs were lost.

## Clustering

Sparse TF-IDF + Louvain, per language (TDT literature: an event is individuated
by its named entities; dense embeddings merge two unrelated protests). Edge
thresholds 0.22 cross-outlet / 0.28 same-outlet — the same-outlet value came
from a threshold sweep showing that raising it breaks true merges before it
removes false ones. Weak edges additionally require shared *name-shaped* rare
terms (capitalised/digit-bearing in Latin; two shared terms in Arabic). An
edgeless graph yields singletons (networkx's Louvain divides by zero on one).

**Cross-language merging** runs on the triage headlines: TF-IDF auto-merge at
0.42, and pairs in the 0.10–0.42 band go to the LLM for a same-event verdict —
the adjudication role the TDT literature reserves for it. Each side carries its
**original title** alongside the English one, because the judge cannot know
"Larache" and "Al-Araiesh" are one city from transliterations alone. Measured
effect on one Morocco day: 2 → 10 merges, later 45.

**Newsroom dedup:** Hespress AR+FR and El Khabar AR+FR are one `newsroom` each.
Outlet counts count newsrooms; within a merged story, the Arabic copy of a
same-newsroom French piece is dropped (the reader prefers French; AR-only
stories keep their translated headline).

## Ranking and UI

Ranked view: stories ordered by **newsroom count first**, salience
(attention_mass + recency + beat) second; 6 on the top page, 14 per country.
Known weakness: an ongoing story loses its launch-day outlets as they age out
of the window and drops down the sort — salience often ranks it correctly while
the cluster-size sort demotes it. Options discussed (bucketed counts,
salience-led top slot, cross-day story persistence); persistence is the real
fix and needs storage.

UI: Google-News-style story blocks with outlet logos (build-time fetch,
lettermark fallback), image proxy at `/img` (domain allowlist with subdomains —
an exact-host list silently blocked 39 of 74 images), day tags in calendar
words (today / yesterday — not "day 2"), and **All headlines grouped by IPTC
topic**, one row per story, collapsed `<details>` per topic with counts,
off_beat in a quieter collapsed group at the end. Nothing is ever deleted from
All headlines — it is the completeness backstop, including for our own
misjudgements.

## CI survival guide (each of these cost a broken run)

- Publishers answer GitHub's datacenter IPs **much** slower than residential
  ones (697s vs 12s for the same enrichment), or wall them entirely
  (L'Économiste sometimes, El Watan always, El Khabar's front door).
- The enrich deadline is enforced **inside** worker threads, per item; workers
  are **daemon threads**, not a ThreadPoolExecutor — a thread stuck in a
  C-level call (lxml parse, trickling socket read) cannot be interrupted, and
  concurrent.futures' atexit join kept the whole process alive for 29 minutes
  with zero log output. Daemon threads can simply be abandoned at the deadline.
- Per-item caps: streamed download bounded in bytes and total time (requests'
  `timeout` is per socket-op, so a trickling server resets it forever);
  documents > 600KB skip trafilatura (the lxml GIL hang).
- `faulthandler` watchdog around enrichment: a hung run dumps every thread's
  stack and dies loudly instead of hitting the job timeout silently.
- `PYTHONUNBUFFERED=1` in the workflow — a killed job otherwise flushes its
  entire log post-mortem, unattributed.

## X / Twitter — commentary on stories, not a second newsroom

Built 2026-08-19 via **twitterapi.io** ($0.15 per 1,000 posts, no minimum).
Its `advanced_search` takes `from:<handle> since_time:<unix>`, so a run pays
only for posts it has not already seen — **well under $1/month** at this volume.

**The other routes were measured and rejected.** nitter is finished: twelve
public instances probed, every one empty, 502, or behind a Cloudflare/Anubis
wall. The official X API is pay-per-use only for new developers since Feb 2026
at $0.005/post read — same data, ~33x the price. Scraping logged-out profile
pages works but caps at ~5 posts, needs a real browser on a residential IP, and
is against X's terms; it is fine for recon and is how the account audit below
was done.

### What the account lists actually produce

Measured over the 7 days to 19 Aug, via the API:

| | posts/week | note |
|---|---|---|
| @Lahcenhaddad | **161** | Istiqlal MP; 71% of all Moroccan volume on his own |
| @SamirBennis | 44 | Morocco World News; with Haddad, 90% of volume |
| @Alilmrabet | 17 | but ~2 real arguments — he posts each in 4-5 languages |
| @Massinissa1973 | 3 | Bloomberg, Rabat; lowest volume, highest hit rate |
| @OmarRADI · @AhmedBenchemsi | 1 each | |
| @DrMCherkaoui | 0 | ~1 per 3 weeks |
| @IntissarFakir | 0 | dormant since 9 Mar 2024; `active: false` |
| **all four Algeria accounts** | **2** | both bare links, no text — Algeria yields nothing |

An earlier probe (11 Aug, via nitter) reported the critical voices as silent and
concluded the list was 88% pro-government. That was wrong twice over: nitter was
under-returning, and Lmrabet's account was suspended at the time — he announced
its return on 18 Aug ("I think it was arrested too"). The skew is real but it is
*volume* skew, not an absence of critical voices.

### Why commentary rows rather than an X column

No post in the measured week carried an event the outlets did not already have.
What X adds is a **position**, and a position is only legible next to the thing
it is about. A standalone X panel would also be empty for Algeria and a single
MP's feed for Morocco.

So posts attach to the story they comment on (`story.posts`), and relevant posts
matching no story fall to a short section at the page bottom (`digest.voices`),
worded as an observation about our own coverage — *"not in the outlets we
track"*, never "censored", because we cannot tell suppression from a story four
hours early or a gap in our source list.

### The two things that make it readable

**Collapsing** (`x_fetch.collapse_duplicates`, free and local, before any LLM
spend) takes 227 posts to 125. Three passes, because one signal does not catch
all three cases: threads share a `conversationId`; multilingual reposts do not
(Lmrabet's Catalan/Spanish/Arabic/French copies have different ids and Arabic
shares no vocabulary with the rest, so they are caught by *same author, minutes
apart, different language*); and near-identical rewordings are caught by
character n-gram TF-IDF.

**Per-author caps** (`x_attach`) do the rest, and they are the load-bearing
part. Haddad wrote 15 posts in four days about one Spanish talk-show booking,
each rephrased rather than repeated — pairwise similarity 0.19–0.51, below any
threshold that is safe for deduplication. No similarity measure separates "said
it again" from "said something new" there. So the cap is editorial: one row per
author per story, **three per author per digest**, with the remainder surfaced
as "+N more today" rather than hidden. The per-digest cap exists because the
per-story cap alone did not work — measured, Haddad's Ceuta posts attached to
five *different* Ceuta stories, one row each.

### Attachment is adjudicated, not thresholded

A one-sentence gloss and a news headline share almost no vocabulary. Measured
against the real 19 Aug Morocco digest:

```
0.145  Lmrabet on who caused the Ceuta rush ↔ "[Opinion] Ceuta: who had an
       interest in making Morocco the culprit?"                (TRUE match)
0.161  Karam on a PM heckled over earthquake recovery ↔ "Colombia searching
       for survivors after earthquake"                        (FALSE match)
```

The false pair outscores the true one, so no threshold works. TF-IDF is used
only to pick the **top 3 candidate stories**, and the LLM decides — the same
adjudication role `merge_by_english` gives it. Cost is ~15 posts × 3 pairs/day.

### Verified, and not

Verified: fetch, pagination and 429 backoff against the live API; collapsing on
a real week (227→125); the caps and one-post-one-story invariant on real data
with a stubbed judge; the rendering, with real posts injected into the digest;
graceful degradation with no key (`x: skipped`, and posts fetched but untriaged
are dropped rather than shown unjudged).

**Not verified: the LLM passes have never run.** There is no `ANTHROPIC_API_KEY`
on the development machine, so `triage_posts` and `adjudicate_post_links` are
wired and type-correct but unobserved. The first real run should be watched, and
`gloss_en` quality and attachment precision checked by hand.

## To do

- **Watch the first X run that has an LLM key.** The triage and adjudication
  passes have never executed. Check `gloss_en` reads as attribution rather than
  assertion, and that attachment is not putting posts under wrong stories.
- **More Algerian X accounts.** The current four produced 2 posts in a week,
  both textless. The layer is live for Algeria and will simply render nothing
  until the list grows — a question for the reader.
- Tunisia and Iraq configs (recon for Tunisia partly done: TSA-style feeds
  exist; see git history of the original plan). **Iraq needs a design decision
  the Maghreb did not:** if its outlets really are weak, X posts there must be
  able to seed standalone stories, not only attach as commentary. That is a
  threshold change in `x_attach`, not a new mechanism.
- Story persistence across days (fixes the ranking weakness above; unlocks
  "day 3" and burst scoring).
- El Watan via residential fetch or proxy, if wanted.
- **Get the reader's own alignment labels.** Every `alignment:` value in the
  repo is my guess — for the news outlets (`state`, `palace_close`,
  `independent`, `critical`, `diaspora`) and now for the X accounts too, where
  they are *visible on every commentary row* as "palace-close", "critical" and
  so on. Two consequences: the editorial-line entropy signal stays weighted 0
  until she confirms them, and until then the labels on X rows are an
  outsider's characterisation of named living people, shown next to their
  words. She is the one who knows whether Haddad reads as palace-close or as
  governing-coalition, and whether Bennis belongs in the same bucket. One line
  per account in `pipeline/config/<country>.yml`.
- Email rendering of the same JSON (Resend + React Email).
