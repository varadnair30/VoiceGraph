import { describe, expect, it } from "vitest";
import type { FinalEvent, StreamEvent } from "../api/types";
import { applyEvent, startTurn } from "./turn";

const final = (answer: string, extra: Partial<FinalEvent> = {}): FinalEvent => ({
  type: "final",
  answer,
  question: "q",
  clarification: false,
  search_query: "q",
  retrieval_retries: 0,
  generation_retries: 0,
  sources: ["a.pdf"],
  chunks: 1,
  from_web: false,
  grounded: true,
  critique: "",
  timings: {},
  time_to_first_token: 1.2,
  ...extra,
});

const run = (...events: StreamEvent[]) => events.reduce(applyEvent, startTurn("q"));

describe("a turn built from stream events", () => {
  it("shows what happens NEXT after each node finishes", () => {
    const statuses: string[] = [];
    let turn = startTurn("q");
    statuses.push(turn.status);
    for (const event of [
      { type: "node", node: "contextualize_question", clarify: false, small_talk: false, rewritten: false },
      { type: "node", node: "retrieve", chunks: 4, query: "q" },
      { type: "node", node: "grade_documents", relevant: 0, of: 4 },
      { type: "node", node: "transform_query", retry: 1, query: "q2" },
      { type: "node", node: "retrieve", chunks: 4, query: "q2" },
      { type: "node", node: "grade_documents", relevant: 2, of: 4 },
      { type: "node", node: "generate", regeneration: 0 },
    ] as StreamEvent[]) {
      turn = applyEvent(turn, event);
      statuses.push(turn.status);
    }
    expect(statuses).toEqual([
      "Understanding your question…",
      "Searching your documents…",
      "Checking which passages are relevant…",
      "Nothing relevant yet — rephrasing the search…",
      "Searching again…",
      "Checking which passages are relevant…",
      "Writing the answer…",
      "Double-checking the answer…",
    ]);
    expect(turn.steps.map((s) => s.label)).toContain("2 of 4 passages are relevant");
  });

  it("streams tokens, and a retraction replaces the text with the correction", () => {
    const turn = run(
      { type: "token", text: "Draft " },
      { type: "token", text: "claim." },
      { type: "answer_retracted", critique: "unsupported" },
      { type: "token", text: "Fixed." },
    );
    expect(turn.text).toBe("Fixed.");
    expect(turn.retractions).toBe(1);
  });

  it("the final event is authoritative", () => {
    const turn = run({ type: "token", text: "partial" }, final("Full answer [1]."));
    expect(turn.phase).toBe("done");
    expect(turn.text).toBe("Full answer [1].");
    expect(turn.final?.sources).toEqual(["a.pdf"]);
  });

  it("an unverified answer stands but is flagged", () => {
    const turn = run({ type: "unverified", critique: "x" }, final("Shaky.", { grounded: false }));
    expect(turn.unverified).toBe(true);
    expect(turn.phase).toBe("done");
  });

  it("pauses at the web-search gate with the proposal", () => {
    const proposal = { question: "q", query: "q", attempts: 3, proposal: "Should I search the web?" };
    const turn = run({ type: "interrupt", proposal });
    expect(turn.phase).toBe("paused");
    expect(turn.proposal).toEqual(proposal);
  });

  it("labels compound searches, small talk and errors", () => {
    expect(run({ type: "node", node: "retrieve", chunks: 7, parts: ["a?", "b?"] }).steps[0].label).toBe(
      "Searched your documents in 2 parts — 7 passages",
    );
    expect(run({ type: "node", node: "contextualize_question", small_talk: true, clarify: false }).status).toBe(
      "Replying…",
    );
    expect(run({ type: "node", node: "web_search", results: 3, query: "NWT Inc. dress code policy" }).steps[0].label).toBe(
      "Searched the web for “NWT Inc. dress code policy” — 3 results",
    );
    const failed = run({ type: "error", error: "RuntimeError", message: "boom" });
    expect([failed.phase, failed.error]).toEqual(["error", "boom"]);
  });
});
