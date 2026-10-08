import type { FinalEvent } from "../api/types";
import type { Step } from "../state/turn";

const NODE_NAMES: Record<string, string> = {
  contextualize_question: "understand",
  retrieve: "search",
  grade_documents: "check relevance",
  transform_query: "rephrase",
  propose_web_search: "web gate",
  web_search: "web search",
  generate: "write",
  reflect: "double-check",
  clarify: "ask back",
};

/** "How I got this": the steps a turn took, and where the time went. */
export function Trace({ steps, final }: { steps: Step[]; final: FinalEvent | null }) {
  if (!steps.length && !final) return null;
  const timings = final ? Object.entries(final.timings) : [];
  const total = timings.reduce((sum, [, t]) => sum + t.seconds, 0);
  return (
    <details className="trace">
      <summary>
        How I got this
        {final?.time_to_first_token != null && <span className="muted"> · first word in {final.time_to_first_token.toFixed(1)}s</span>}
        {total > 0 && <span className="muted"> · {total.toFixed(1)}s total</span>}
      </summary>
      {steps.length > 0 && (
        <ol className="steps">
          {steps.map((step, i) => (
            <li key={i}>{step.label}</li>
          ))}
        </ol>
      )}
      {timings.length > 0 && (
        <div className="timings">
          {timings.map(([node, t]) => (
            <div key={node} className="timing">
              <span>{NODE_NAMES[node] ?? node}{t.runs > 1 ? ` ×${t.runs}` : ""}</span>
              <span className="bar" style={{ width: `${Math.max(2, (t.seconds / total) * 100)}%` }} />
              <span className="muted">{t.seconds.toFixed(1)}s</span>
            </div>
          ))}
        </div>
      )}
    </details>
  );
}
