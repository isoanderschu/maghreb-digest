import fs from "node:fs";
import path from "node:path";
import LabelTool from "@/components/LabelTool";
import Shell from "@/components/Shell";
import { availableCountries } from "@/lib/data";

export const metadata = { title: "Label stories — Maghreb & Iraq digest" };

export default function LabelPage() {
  const file = path.join(process.cwd(), "data", "labelset.json");
  // The model's own verdict stays on the server. It is kept in labelset.json so
  // agreement can be scored afterwards, but shipping it to the browser would put
  // it one devtools panel away from the person whose independent judgement is
  // the entire point of the exercise.
  const set = fs.existsSync(file)
    ? (JSON.parse(fs.readFileSync(file, "utf8")) as {
        version: string;
        stories: Record<string, unknown>[];
      })
    : { version: "none", stories: [] };
  // model_beat AND split stay on the server: the verdict because seeing it
  // turns judging into rubber-stamping, the split because knowing a story is
  // "the test set" is its own subtle nudge.
  const rows = set.stories.map(
    ({ model_beat, split, ...visible }) => visible,
  ) as never[];

  return (
    <Shell
      title="Label stories"
      meta="Teach the digest what matters"
      current="label"
      available={availableCountries()}
    >
      <div className="fb-page">
        <p className="fb-lede">
          Judge each story as the reader would. The sample is deliberately
          awkward — it over-weights the calls the system is least sure about, so
          your answers are worth more than a random selection would be. The
          machine&rsquo;s own verdict is hidden on purpose: seeing it first turns
          this into rubber-stamping.
        </p>
        <LabelTool rows={rows} version={set.version} />
      </div>
    </Shell>
  );
}
