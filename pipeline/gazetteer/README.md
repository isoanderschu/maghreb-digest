# Gazetteer

Canonical Latin spellings for the Arabic place and institution names that turn
up in headlines, so the labeller does not have to *guess* them. The failure it
fixes: Arabic omits short vowels, so a model translating تبسة guesses the
pronunciation and writes "Tafessa"; the province is **Tébessa**. That is a fact,
not a fluency problem, so we look it up instead of generating it — which also
means the gazetteer carries no LLM-hallucination risk of its own.

The lookup feeds `pipeline/src/gazetteer.py`, which matches the names present in
a batch and injects only those into the triage prompt as `known_names`
(terminology-aware prompting), advisory so the model still ignores a hit that is
the ordinary word rather than the name (جامعة = "university", not the town).

## Files

- `gazetteer.json` — the built artifact the pipeline reads. **Committed.**
- `build.py` — rebuilds it: GeoNames locations + `gov_terms.yml`.
- `build_locations.py` — the locations half, from GeoNames.
- `gov_terms.yml` — the curated government-terms half.
- `cache/`, `locations.json` — GeoNames dumps and the intermediate. **Ignored.**

## Sources, and why

- **Locations: GeoNames** (CC-BY). Per-country dumps for DZ, MA, TN, IQ and EH
  (Western Sahara — Morocco's beat, its own country code), with the
  `alternateNamesV2` table giving language-tagged (ar/en/fr) names. Admin
  divisions of every level, plus administrative seats and towns above 40k. This
  is human-curated authoritative data: ولاية تلمسان → Tlemcen is a lookup.
- **People and parties: Wikipedia** (`build_people.py` -> `people.json`). An
  article's Arabic title is the Arabic Wikipedia's own name for that party or
  person, so the mapping is a lookup, not a transcription. Two layers: every
  page in the relevant national categories, plus a CURATED core
  (`core_names.yml`) of the parties and officeholders that actually appear in
  headlines. The core list contains only ENGLISH names - chosen editorially -
  and their Arabic spelling is resolved from Wikipedia, with `aliases_ar` for
  the headline short forms Wikipedia has no article for (papers write
  "الأحرار", never "التجمع الوطني للأحرار"). This exists because a real day's
  audit found أوجار's party "الأحرار" (the RNI) rendered as "Istiqlal" - a
  different party - and the budget minister لقجع as "Loujouq".
- **Government terms: curated** (`gov_terms.yml`). There is no single dump of
  "how this ministry is rendered in English", so these are hand-written and kept
  to standard, verifiable renderings — MSA vocabulary any dictionary agrees on,
  plus each country's well-known named institutions. Anything contested is left
  out; a missing term simply degrades to the model's own output, so omission
  never regresses anything.

## Rebuilding

```bash
pip install pyyaml
python pipeline/gazetteer/build.py     # re-downloads GeoNames to cache/, writes gazetteer.json
```

Rebuilding changes `gazetteer.version()`, which is part of the label-cache key,
so every headline that could have used a name is relabelled on the next run.

## Known limits

- **Country/capital homonyms are excluded.** In Arabic a country and its
  capital share a name (الجزائر, تونس) and GeoNames carries only the city, so
  the hint actively misled - measured, "12 countries including ALGERIA" was
  being told to write "Algiers", ten times in one day. Those are stoplisted;
  the model reads them correctly unaided.
- **Precision vs recall on common-word names.** A bare toponym that is also an
  everyday word (جامعة, الوادي) is excluded via `_STOPWORDS` in
  `gazetteer.py` rather than risk a false hint; grow that set as collisions
  surface. Rare place names below the population floor are simply absent, and
  fall back to the model's guess.
- **Romanisation choice.** Where several spellings are valid the GeoNames
  preferred English form is taken (Laayoune); the French label is kept
  alongside for the reader's convention.
