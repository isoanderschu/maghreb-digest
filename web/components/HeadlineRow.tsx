import SourceMark from "@/components/SourceMark";
import { outletCount, type Story } from "@/lib/data";
import { daysAgo } from "@/lib/format";

const ARABIC = /[؀-ۿݐ-ݿ]/;

/** One STORY as a single line, for the All-headlines backstop.
 *
 *  Deliberately one row per story rather than per article. The flat version
 *  listed every article row, so a story carried by twelve outlets appeared
 *  twelve times; the extra outlets are now a count instead of repetition.
 */
export default function HeadlineRow({
  story,
  digestDate,
  ranked = false,
}: {
  story: Story;
  digestDate: string;
  ranked?: boolean;
}) {
  const lead = story.articles.find((a) => a.is_lead) ?? story.articles[0];
  const others = outletCount(story) - 1;
  const title = story.headline_en || lead.title;

  return (
    <div className="hrow">
      <span className="hrow-who">
        <SourceMark sourceName={lead.source_name} size={15} />
        {lead.source_name}
      </span>
      <span className="hrow-what">
        <a
          href={lead.url}
          target="_blank"
          rel="noopener noreferrer"
          dir={ARABIC.test(title) ? "rtl" : "ltr"}
        >
          {title}
        </a>
        {others > 0 && (
          <span className="hrow-more">
            +{others} {others === 1 ? "outlet" : "outlets"}
          </span>
        )}
        {ranked && <span className="hrow-ranked">in overview</span>}
      </span>
      <time>{daysAgo(lead.published_at, new Date(`${digestDate}T00:00:00Z`))}</time>
    </div>
  );
}
