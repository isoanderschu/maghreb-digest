import { COUNTRIES } from "@/lib/data";

export default function Shell({
  title,
  meta,
  date,
  stats,
  current,
  available,
  children,
}: {
  title: string;
  /** Simple one-line subtitle (feedback page). Ignored when `stats`/`date` are
   *  given, which render the richer masthead. */
  meta?: string;
  /** Shown on the right of the title, more prominent than the stat boxes. */
  date?: string;
  /** Small boxed facts under the title: ["last 48h", "345 articles", …]. */
  stats?: string[];
  current: string;
  available: string[];
  children: React.ReactNode;
}) {
  return (
    <div className="wrap">
      <header className="masthead">
        <div className="masthead-top">
          <h1>{title}</h1>
          {date && (
            <div className="masthead-date">
              {/* European dd/mm/yyyy from the pipeline's ISO yyyy-mm-dd. A
                  string reshuffle, so no timezone can shift the day. */}
              {date.replace(/^(\d{4})-(\d{2})-(\d{2})$/, "$3/$2/$1")}
            </div>
          )}
        </div>
        {stats && stats.length > 0 ? (
          <div className="masthead-stats">
            {stats.map((s) => (
              <span className="stat" key={s}>
                {s}
              </span>
            ))}
          </div>
        ) : (
          meta && <div className="meta">{meta}</div>
        )}
      </header>

      <nav className="nav">
        <a href="/" aria-current={current === "top" ? "page" : undefined}>
          Home
        </a>
        {COUNTRIES.map((c) => {
          const ready = available.includes(c.slug);
          return (
            <a
              key={c.slug}
              href={ready ? `/${c.slug}` : "/"}
              data-empty={!ready}
              aria-current={current === c.slug ? "page" : undefined}
              title={ready ? undefined : "Not built yet"}
            >
              {c.flag} {c.name}
            </a>
          );
        })}
        <a
          className="nav-feedback"
          href="/feedback"
          aria-current={current === "feedback" ? "page" : undefined}
        >
          Feedback
        </a>
      </nav>

      {children}
    </div>
  );
}
