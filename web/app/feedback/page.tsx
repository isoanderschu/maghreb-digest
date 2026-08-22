import FeedbackForm from "@/components/FeedbackForm";
import Shell from "@/components/Shell";
import { availableCountries } from "@/lib/data";

export const metadata = { title: "Feedback — Maghreb & Iraq digest" };

export default function FeedbackPage() {
  return (
    <Shell
      title="Feedback"
      meta="Tell us what to fix or improve"
      current="feedback"
      available={availableCountries()}
    >
      <div className="fb-page">
        <p className="fb-lede">
          Give feedback here on any issues or things that should be improved.
          You can include screenshots and text. Notes go straight to the
          maintainer.
        </p>

        {/* Whether the deployment can actually send mail is known here, on the
            server, so the form can render the right control from the start
            instead of discovering it by failing a request. */}
        <FeedbackForm emailReady={Boolean(process.env.RESEND_API_KEY)} />

        <details className="fb-shots">
          <summary>How to take a screenshot</summary>
          <div className="fb-shots-body">
            <p>
              <strong>Mac.</strong> Press{" "}
              <kbd>⌘</kbd> <kbd>Shift</kbd> <kbd>4</kbd>, then drag over the area
              you want. It saves to the desktop, and you can drag it in or use{" "}
              <em>Add screenshot</em>. To copy a region straight to the
              clipboard (to paste into the box above), add{" "}
              <kbd>Control</kbd>: <kbd>⌘</kbd> <kbd>Shift</kbd>{" "}
              <kbd>Control</kbd> <kbd>4</kbd>, then paste with{" "}
              <kbd>⌘</kbd> <kbd>V</kbd>.
            </p>
            <p>
              <strong>Windows.</strong> Press{" "}
              <kbd>Windows</kbd> <kbd>Shift</kbd> <kbd>S</kbd> to open Snip &amp;
              Sketch, drag over the area, and it copies to the clipboard — then
              paste it into the box above with <kbd>Ctrl</kbd> <kbd>V</kbd>.
              (Pressing <kbd>PrtScn</kbd> alone copies the whole screen.)
            </p>
          </div>
        </details>
      </div>
    </Shell>
  );
}
