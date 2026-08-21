import { COUNTRIES } from "@/lib/data";

export default function Shell({
  title,
  meta,
  current,
  available,
  children,
}: {
  title: string;
  meta?: string;
  current: string;
  available: string[];
  children: React.ReactNode;
}) {
  return (
    <div className="wrap">
      <header className="masthead">
        <h1>{title}</h1>
        {meta && <div className="meta">{meta}</div>}
      </header>

      <nav className="nav">
        <a href="/" aria-current={current === "top" ? "page" : undefined}>
          Top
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
