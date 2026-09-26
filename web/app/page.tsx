import Shell from "@/components/Shell";
import StoryBlock from "@/components/StoryBlock";
import {
  COUNTRIES,
  availableCountries,
  getDigest,
  overview,
  visibleStories,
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
      return { country: c, digest, stories: overview(digest, 2).map((it) => it.lead) };
    },
  );

  const built = sections.length;

  return (
    <Shell
      title="Daily News Briefing"
      date={built === 0 ? undefined : sections[0].digest.digest_date}
      meta={built === 0 ? "No digests built yet" : undefined}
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
                All <span className="count-box">{visibleStories(digest).length}</span>{" "}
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
    </Shell>
  );
}
