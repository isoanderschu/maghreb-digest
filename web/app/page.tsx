import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import {
  COUNTRIES,
  availableCountries,
  getDigest,
  rankedStories,
} from "@/lib/data";

export default function TopPage() {
  const available = availableCountries();

  // Per country, never pooled. The countries publish at very different volumes,
  // so one global sort would bury the quieter ones entirely.
  //
  // TWO stories each, not six. At six this page was the country pages printed
  // one after another - the same blocks, the same order, just less of them -
  // which is no reason for a page to exist. Two per country is a front page:
  // eight blocks that fit in a screen or so and answer "is anything big
  // happening anywhere today", with the country pages one click away for the
  // answer to "what is happening in Morocco".
  const sections = COUNTRIES.filter((c) => available.includes(c.slug)).map(
    (c) => {
      const digest = getDigest(c.slug)!;
      return { country: c, digest, stories: rankedStories(digest, 2) };
    },
  );

  const built = sections.length;
  const total = COUNTRIES.length;

  return (
    <Shell
      title="Maghreb & Iraq"
      meta={
        built === 0
          ? "No digests built yet"
          : `Top stories · ${built} of ${total} countries built · ${sections[0].digest.digest_date}`
      }
      current="top"
      available={available}
    >
      {built === 0 && (
        <p className="empty">
          No digest data yet. Run <code>python run.py morocco</code> in the
          pipeline directory to build one.
        </p>
      )}

      {sections.map(({ country, digest, stories }) => (
        <section key={country.slug}>
          <div className="section-head">
            <h2>
              {country.flag} {country.name}
            </h2>
            <span className="note">
              <a className="allbtn" href={`/${country.slug}`}>
                All <span className="count-box">{digest.stats.visible}</span>{" "}
                stories &rsaquo;
              </a>
            </span>
          </div>
          {stories.length === 0 ? (
            <p className="empty">Nothing surfaced for {country.name} today.</p>
          ) : (
            stories.map((s, i) => (
              <StoryBlock
                key={s.id}
                story={s}
                digestDate={digest.digest_date}
                featured={i === 0}
              />
            ))
          )}
        </section>
      ))}

      {built > 0 && built < total && (
        <p className="empty">
          {COUNTRIES.filter((c) => !available.includes(c.slug))
            .map((c) => c.name)
            .join(", ")}{" "}
          not built yet — Morocco is the pilot country. The pipeline is
          per-country by design, so adding the others is a config file each.
        </p>
      )}
    </Shell>
  );
}
