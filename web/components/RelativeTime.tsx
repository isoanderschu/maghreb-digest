"use client";

import { useEffect, useState } from "react";
import { relativeTime } from "@/lib/format";

/** "7h ago", counted from the reader's clock.
 *
 *  Pages are rendered at build time, hours before they are read, so the
 *  server cannot know the reader's "now". The first render, on the server and
 *  in the browser alike, shows the fixed Berlin time; the relative wording
 *  replaces it once the page is running. Rendering the relative text straight
 *  away made the two disagree and React rejected the page (error #418). */
export default function RelativeTime({ iso }: { iso: string }) {
  const [now, setNow] = useState<number | null>(null);

  useEffect(() => {
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 60_000);
    return () => clearInterval(timer);
  }, []);

  return (
    <time dateTime={iso}>
      {now === null ? berlinStamp(iso) : relativeTime(iso, now)}
    </time>
  );
}

/** "14/12 05:40", Berlin time. Built from numeric parts only, because the
 *  wording of a formatted date differs between engines (Node, Chrome and
 *  Safari join date and time differently), which would bring the mismatch
 *  back. */
function berlinStamp(iso: string): string {
  const parts = new Intl.DateTimeFormat("en-GB", {
    day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit",
    hourCycle: "h23", timeZone: "Europe/Berlin",
  }).formatToParts(new Date(iso));
  const get = (type: string) => parts.find((p) => p.type === type)?.value ?? "";
  return `${get("day")}/${get("month")} ${get("hour")}:${get("minute")}`;
}
