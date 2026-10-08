import type { FinalEvent } from "../api/types";
import type { Step } from "../state/turn";
import { Trace } from "./Trace";

type Props = {
  text: string;
  final?: FinalEvent | null;
  steps?: Step[];
  status?: string; // set while the turn is running: the live "buffering" line
  retractions?: number;
  unverified?: boolean;
  error?: string | null;
};

/** One assistant message: the answer, its badges and sources, and how it was made. */
export function Answer({ text, final, steps = [], status, retractions = 0, unverified, error }: Props) {
  const notVerified = unverified || final?.grounded === false;
  return (
    <div className="message assistant">
      {status && (
        <div className="status" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          {status}
        </div>
      )}
      {text && <div className="text">{text}</div>}
      {error && <div className="error-text">Something went wrong: {error}</div>}
      {(final || retractions > 0) && (
        <div className="badges">
          {final?.from_web && <span className="badge web">From a web search</span>}
          {retractions > 0 && <span className="badge corrected">Corrected after a check</span>}
          {notVerified && <span className="badge warn">Couldn’t fully verify this against the sources</span>}
          {final?.grounded === true && !final.from_web && <span className="badge ok">Checked against your documents</span>}
        </div>
      )}
      {final && final.sources.length > 0 && (
        <div className="sources">
          Sources:{" "}
          {final.sources.map((source) => (
            <span key={source} className="source">
              {source.startsWith("web: ") ? (
                <a href={source.slice(5)} target="_blank" rel="noreferrer">
                  {new URL(source.slice(5)).hostname}
                </a>
              ) : (
                source
              )}
            </span>
          ))}
        </div>
      )}
      <Trace steps={steps} final={final ?? null} />
    </div>
  );
}
