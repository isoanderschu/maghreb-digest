import { lettermark, logoFor } from "@/lib/data";

/** Outlet identity mark: the real logo where we have a usable one, otherwise a
 *  stable lettermark. Google News shows a favicon beside every source line;
 *  this is the same idea, but a 16px icon scaled up reads worse than two clean
 *  letters, so below that threshold we draw our own. */
export default function SourceMark({
  sourceName,
  size = 18,
}: {
  sourceName: string;
  size?: number;
}) {
  const logo = logoFor(sourceName);
  if (logo) {
    return (
      <img
        className="mark"
        src={logo}
        alt=""
        width={size}
        height={size}
        loading="lazy"
      />
    );
  }
  const { text, hue } = lettermark(sourceName);
  return (
    <span
      className="mark mark-letter"
      style={{
        width: size,
        height: size,
        fontSize: size * 0.46,
        background: `hsl(${hue} 42% 42%)`,
      }}
      aria-hidden="true"
    >
      {text}
    </span>
  );
}
