import type { Proposal } from "../api/types";

/** The web-search gate (Stage 4's interrupt()): nothing is searched without a yes. */
export function GateCard({
  proposal,
  onAnswer,
  disabled,
  voice = false,
  textShown = false,
}: {
  proposal: Proposal;
  onAnswer: (approved: boolean) => void;
  disabled: boolean;
  voice?: boolean; // in voice mode the answer is spoken
  textShown?: boolean; // the question is already in the conversation above
}) {
  return (
    <div className={`message assistant gate ${textShown ? "compact" : ""}`}>
      {!textShown && <div className="text">{proposal.proposal}</div>}
      {voice ? (
        <div className="muted small">Say “yes” or “no”.</div>
      ) : (
        <div className="gate-buttons">
          <button className="primary" disabled={disabled} onClick={() => onAnswer(true)}>
            Yes, search the web
          </button>
          <button disabled={disabled} onClick={() => onAnswer(false)}>
            No
          </button>
        </div>
      )}
    </div>
  );
}
