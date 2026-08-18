# Maghreb & Iraq — daily digest

A daily digest of **domestic affairs and public discourse** in Morocco, Algeria,
Tunisia and Iraq. One question per country: *what is this country arguing about
today.* Built for one reader: a political scientist who loses Factiva in autumn
2026.

**Status (2026-08-13):** Morocco and Algeria are live. Tunisia and Iraq are
config files waiting to be written. The nightly workflow is currently
**disabled** (`gh workflow enable digest.yml` to resume). X/Twitter is the next
step — research done, integration not started; see *X/Twitter* below.

## How it works

```
GitHub Actions (cron 03:30 UTC, one matrix job per country)
  fetch → URL gate → junk filter → enrich → cluster
    → triage (LLM, ALL stories)        headline_en + beat level + IPTC topic
    → cross-language merge             TF-IDF on English headlines
        + LLM adjudication             borderline pairs, with original titles
    → newsroom dedup                   Hespress AR copy dropped if FR exists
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

Without `ANTHROPIC_API_KEY` the digest still publishes, but degraded: no English
headlines or summaries, no relevance judgements (regex fallback in `beat.py`),
no cross-language merging. With it, everything runs on Haiku 4.5 for **under
$0.05 per country per day**, and label caches (keyed on article-URL set + a
hash of the prompt, so editing a prompt invalidates every cached verdict) cut
that further.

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

## X / Twitter — the next step (research done 2026-08-11)

Eight Morocco accounts measured via nitter.net (recon only; nitter.net is the
last live instance and violates X ToS — not a production route):

- **41 posts in 7 days across all eight**; 12 in a 48h window vs 252 news
  articles. X would be ~5% of inflow.
- **88% of volume is two accounts** (@Lahcenhaddad — sitting Istiqlal MP — and
  @SamirBennis), essentially one running pro-Rabat polemic about Spain/Ceuta.
  The critical voices picked for balance (@OmarRADI, @Alilmrabet,
  @AhmedBenchemsi) produced one post between them; @IntissarFakir is 884 days
  dormant. **An X layer on this list would skew the digest pro-government on
  exactly the story it matters for.**
- Zero posts broke a story the news pipeline didn't already have.

Production access options: **official X API pay-per-use** ($0.005/read ≈
$1.80/mo at this volume — compliant, recommended) or **twitterapi.io**
($0.00015/read ≈ $0.05/mo, third-party). Recommended shape when built:
**commentary rows attached to existing story clusters** ("how are elite voices
framing this"), never standalone stories; keyword prefilter + triage per post.
Prerequisite worth resolving first: rebalance the account list with active
independent/critical voices — a question for the reader, who knows who actually
posts.

## To do

- **Rebalance the Morocco X account list before building the X layer.** 88% of
  measured volume is two pro-Rabat voices (@Lahcenhaddad, @SamirBennis); the
  critical/independent picks (@OmarRADI, @Alilmrabet, @AhmedBenchemsi) posted
  once between them in a week and @IntissarFakir is 884 days dormant. Building
  X on this list as-is would skew the digest pro-government on exactly the
  story — Ceuta/Spain — it matters most for. Needs the reader's input: she
  will know who is actually posting worth reading. See *X / Twitter* above.
- Tunisia and Iraq configs (recon for Tunisia partly done: TSA-style feeds
  exist; see git history of the original plan).
- Story persistence across days (fixes the ranking weakness above; unlocks
  "day 3" and burst scoring).
- El Watan via residential fetch or proxy, if wanted.
- Editorial-line entropy: computed, weighted 0, tags are an outsider's guess —
  needs the reader's own labels before it can be turned on.
- Email rendering of the same JSON (Resend + React Email).
- X integration per above, after the account-list question.
