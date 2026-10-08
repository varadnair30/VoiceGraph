import type { Proposal } from "../api/types";

/** The web-search gate (Stage 4's interrupt()): nothing is searched without a yes. */
export function GateCard({
  proposal,
  onAnswer,
  disabled,
}: {
  proposal: Proposal;
  onAnswer: (approved: boolean) => void;
  disabled: boolean;
}) {
  return (
    <div className="message assistant gate">
      <div className="text">{proposal.proposal}</div>
      <div className="gate-buttons">
        <button className="primary" disabled={disabled} onClick={() => onAnswer(true)}>
          Yes, search the web
        </button>
        <button disabled={disabled} onClick={() => onAnswer(false)}>
          No
        </button>
      </div>
    </div>
  );
}
