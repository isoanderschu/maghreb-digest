"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

type Row = {
  id: string;
  country: string;
  date: string;
  headline: string;
  summary: string;
  topic: string | null;
  outlets: number;
  sources: { name: string; title: string }[];
  model_beat: string | null;
};

/** The four calls, in the reader's language rather than the pipeline's. They map
 *  onto the beat levels the prompt already uses, but a labeller should be
 *  answering "would she want this" - not guessing at our taxonomy. */
const CHOICES = [
  { key: "1", value: "must_show", label: "Must show", hint: "she'd be annoyed to miss it" },
  { key: "2", value: "useful", label: "Useful", hint: "worth her time, not urgent" },
  { key: "3", value: "headlines_only", label: "Headlines only", hint: "keep it, don't feature it" },
  { key: "4", value: "exclude", label: "Exclude", hint: "not her beat at all" },
] as const;

const STORE = "digest-labels-v1";

export default function LabelTool({ rows }: { rows: Row[] }) {
  const [labels, setLabels] = useState<Record<string, string>>({});
  const [i, setI] = useState(0);
  const [sent, setSent] = useState<"idle" | "sending" | "ok" | "err">("idle");

  // Resume where we left off. Labelling 200 stories is not one sitting.
  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORE);
      if (raw) {
        const saved = JSON.parse(raw) as Record<string, string>;
        setLabels(saved);
        const next = rows.findIndex((r) => !saved[r.id]);
        setI(next === -1 ? rows.length - 1 : next);
      }
    } catch {
      /* private window, cleared storage - start fresh */
    }
  }, [rows]);

  const done = Object.keys(labels).length;
  const row = rows[i];

  const choose = useCallback(
    (value: string) => {
      if (!row) return;
      setLabels((prev) => {
        const next = { ...prev, [row.id]: value };
        try {
          localStorage.setItem(STORE, JSON.stringify(next));
        } catch {
          /* ignore */
        }
        return next;
      });
      setI((k) => Math.min(k + 1, rows.length - 1));
    },
    [row, rows.length],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const hit = CHOICES.find((c) => c.key === e.key);
      if (hit) {
        e.preventDefault();
        choose(hit.value);
      } else if (e.key === "ArrowLeft") {
        setI((k) => Math.max(0, k - 1));
      } else if (e.key === "ArrowRight") {
        setI((k) => Math.min(rows.length - 1, k + 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [choose, rows.length]);

  async function send() {
    setSent("sending");
    const payload = rows
      .filter((r) => labels[r.id])
      .map((r) => ({
        id: r.id,
        country: r.country,
        headline: r.headline,
        human: labels[r.id],
        model_beat: r.model_beat,
      }));
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          note: `Story labels: ${payload.length} of ${rows.length}.\n\nJSON attached.`,
          page: "/label",
          images: [
            {
              filename: `labels-${new Date().toISOString().slice(0, 10)}.json`,
              content: btoa(
                String.fromCharCode(
                  ...new TextEncoder().encode(JSON.stringify(payload, null, 1)),
                ),
              ),
            },
          ],
        }),
      });
      setSent(res.ok ? "ok" : "err");
    } catch {
      setSent("err");
    }
  }

  const pct = useMemo(
    () => Math.round((done / Math.max(rows.length, 1)) * 100),
    [done, rows.length],
  );

  if (!row) return <p className="empty">No stories to label.</p>;

  return (
    <div className="lab">
      <div className="lab-bar">
        <div className="lab-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="lab-meta">
        <span>
          {i + 1} / {rows.length} · <strong>{done} labelled</strong>
        </span>
        <span>
          {row.country} · {row.date} · {row.outlets} outlet
          {row.outlets === 1 ? "" : "s"}
          {row.topic ? ` · ${row.topic}` : ""}
        </span>
      </div>

      <article className="lab-card">
        <h2>{row.headline}</h2>
        {row.summary && <p className="lab-sum">{row.summary}</p>}
        <ul className="lab-src">
          {row.sources.map((s, k) => (
            <li key={k}>
              <span className="lab-src-name">{s.name}</span> {s.title}
            </li>
          ))}
        </ul>
      </article>

      <div className="lab-choices">
        {CHOICES.map((c) => (
          <button
            key={c.value}
            className={`lab-btn${labels[row.id] === c.value ? " lab-btn-on" : ""}`}
            onClick={() => choose(c.value)}
          >
            <kbd>{c.key}</kbd> {c.label}
            <span className="lab-hint">{c.hint}</span>
          </button>
        ))}
      </div>

      <div className="lab-foot">
        <span>Keys 1–4 to judge · ← → to move without judging</span>
        <button className="fb-btn" onClick={send} disabled={!done || sent === "sending"}>
          {sent === "sending"
            ? "Sending…"
            : sent === "ok"
              ? "Sent ✓"
              : `Send ${done} labels`}
        </button>
      </div>
      {sent === "err" && (
        <p className="fb-error">Could not send. Labels are saved locally — retry.</p>
      )}
    </div>
  );
}
