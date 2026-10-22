// One turn in progress, built from the backend's stream events.
//
// The status line is the "buffering" indicator: node events arrive when a
// node FINISHES, so after each one the status says what the graph is doing
// NEXT ("Checking relevance…" once retrieve is done). Each finished node also
// becomes a step in the turn's trace, with its details.

import type { FinalEvent, NodeEvent, Proposal, StreamEvent } from "../api/types";

export type Step = { node: string; label: string };

export type Turn = {
  question: string;
  phase: "running" | "paused" | "done" | "error";
  status: string; // what is happening right now
  steps: Step[];
  text: string; // the answer as it streams
  retractions: number; // answers withdrawn and rewritten
  unverified: boolean;
  proposal: Proposal | null;
  proposalShown: boolean; // the web-search question is already in the conversation as a message
  final: FinalEvent | null;
  error: string | null;
};

export function startTurn(question: string, status = "Understanding your question…"): Turn {
  return {
    question,
    phase: "running",
    status,
    steps: [],
    text: "",
    retractions: 0,
    unverified: false,
    proposal: null,
    proposalShown: false,
    final: null,
    error: null,
  };
}

const num = (value: unknown) => (typeof value === "number" ? value : 0);

/** What a finished node did, for the trace. */
export function stepLabel(event: NodeEvent): string {
  switch (event.node) {
    case "contextualize_question":
      if (event.small_talk) return "Small talk — no search needed";
      if (event.clarify) return "The question needs clarifying";
      return event.rewritten ? `Understood as: “${String(event.question ?? "")}”` : "Understood the question";
    case "retrieve": {
      const parts = Array.isArray(event.parts) ? event.parts.length : 0;
      return parts > 1
        ? `Searched your documents in ${parts} parts — ${num(event.chunks)} passages`
        : `Searched your documents — ${num(event.chunks)} passages`;
    }
    case "grade_documents":
      return `${num(event.relevant)} of ${num(event.of)} passages are relevant`;
    case "transform_query":
      return `Rephrased the search (retry ${num(event.retry)}): “${String(event.query ?? "")}”`;
    case "propose_web_search":
      return event.approved ? "Web search approved" : "Web search declined";
    case "web_search":
      return event.query
        ? `Searched the web for “${String(event.query)}” — ${num(event.results)} results`
        : `Read ${num(event.results)} web results`;
    case "generate":
      return num(event.regeneration) > 0 ? "Rewrote the answer" : "Wrote the answer";
    case "reflect":
      return event.grounded ? "Checked against the sources" : "The check found a problem";
    case "clarify":
      return "Asked you to clarify";
    default:
      return event.node;
  }
}

/** What the graph does next, after this node finished — the live status. */
export function nextStatus(event: NodeEvent): string {
  switch (event.node) {
    case "contextualize_question":
      return event.clarify || event.small_talk ? "Replying…" : "Searching your documents…";
    case "retrieve":
      return "Checking which passages are relevant…";
    case "grade_documents":
      return num(event.relevant) > 0 ? "Writing the answer…" : "Nothing relevant yet — rephrasing the search…";
    case "transform_query":
      return "Searching again…";
    case "propose_web_search":
      return event.approved ? "Searching the web…" : "Writing the answer…";
    case "web_search":
      return "Writing the answer…";
    case "generate":
      return "Double-checking the answer…";
    case "reflect":
      return event.grounded ? "Finishing…" : "Correcting the answer…";
    default:
      return "Working…";
  }
}

export function applyEvent(turn: Turn, event: StreamEvent): Turn {
  switch (event.type) {
    case "thread":
      return turn;
    case "node":
      return {
        ...turn,
        status: nextStatus(event),
        steps: [...turn.steps, { node: event.node, label: stepLabel(event) }],
      };
    case "token":
      return { ...turn, text: turn.text + event.text };
    case "answer_retracted":
      // The streamed answer was rejected; the correction streams in its place.
      return { ...turn, text: "", retractions: turn.retractions + 1, status: "Correcting the answer…" };
    case "unverified":
      return { ...turn, unverified: true };
    case "interrupt":
      return { ...turn, phase: "paused", proposal: event.proposal, status: "" };
    case "final":
      return { ...turn, phase: "done", final: event, text: event.answer, status: "" };
    case "error":
      return { ...turn, phase: "error", error: event.message || event.error, status: "" };
  }
}
