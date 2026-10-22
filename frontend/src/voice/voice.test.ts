import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { FinalEvent } from "../api/types";
import { useConversation } from "../state/useConversation";
import { pcmToFloat, voiceSocketUrl } from "./voiceClient";

describe("the voice client's plumbing", () => {
  it("builds the WebSocket URL on the page's own host", () => {
    const page = { protocol: "http:", host: "localhost:5173" } as Location;
    expect(voiceSocketUrl("t1", true, page)).toBe("ws://localhost:5173/api/voice?barge_in=true&thread_id=t1");
    expect(voiceSocketUrl(null, false, { protocol: "https:", host: "vg.example" } as Location)).toBe(
      "wss://vg.example/api/voice?barge_in=false",
    );
  });

  it("turns int16 PCM into Web Audio samples", () => {
    const pcm = new Int16Array([0, 16384, -32768, 32767]).buffer;
    expect(Array.from(pcmToFloat(pcm))).toEqual([0, 0.5, -1, 32767 / 32768]);
  });
});

const FINAL: FinalEvent = {
  type: "final",
  answer: "Canberra is the capital [1].",
  question: "q",
  clarification: false,
  search_query: "q",
  retrieval_retries: 0,
  generation_retries: 0,
  sources: ["au.md"],
  chunks: 1,
  from_web: false,
  grounded: true,
  critique: "",
  timings: {},
  time_to_first_token: 1,
};

describe("voice turns in the conversation", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ threads: [] }), { headers: { "content-type": "application/json" } })),
    );
  });
  afterEach(() => vi.unstubAllGlobals());

  it("a spoken question and its answer land like typed ones", async () => {
    const { result } = renderHook(() => useConversation());
    act(() => result.current.voiceEvent({ type: "user", text: "what is the capital?" }));
    act(() => result.current.voiceEvent({ type: "node", node: "retrieve", chunks: 1 }));
    expect(result.current.turn?.status).toBe("Checking which passages are relevant…");
    act(() => result.current.voiceEvent(FINAL));

    expect(result.current.turn).toBeNull();
    expect(result.current.messages.map((m) => [m.role, m.content])).toEqual([
      ["user", "what is the capital?"],
      ["assistant", "Canberra is the capital [1]."],
    ]);
    expect(result.current.messages[1].final?.sources).toEqual(["au.md"]);
  });

  it("a mumbled reply to the gate keeps the gate open", async () => {
    const proposal = { question: "q", query: "q", attempts: 3, proposal: "Should I search the web?" };
    const { result } = renderHook(() => useConversation());
    act(() => result.current.voiceEvent({ type: "user", text: "capital of australia?" }));
    act(() => result.current.voiceEvent({ type: "interrupt", proposal }));
    expect(result.current.turn?.phase).toBe("paused");
    // Spoken, so it's in the conversation right away (live, it used to vanish).
    expect(result.current.messages.at(-1)).toEqual({ role: "assistant", content: "Should I search the web?" });
    expect(result.current.turn?.proposalShown).toBe(true);

    act(() => result.current.voiceEvent({ type: "user", text: "hmm" }));
    act(() => result.current.voiceEvent({ type: "note", kind: "reask", text: "Sorry, I didn't catch that." }));
    expect(result.current.turn?.proposal).toEqual(proposal);
    expect(result.current.messages.filter((m) => m.content === "Should I search the web?")).toHaveLength(1);

    act(() => result.current.voiceEvent({ type: "user", text: "Okay. Bye." }));
    act(() => result.current.voiceEvent({ type: "note", kind: "goodbye", text: "Goodbye!" }));
    expect(result.current.turn).toBeNull();
    expect(result.current.messages.at(-1)).toEqual({ role: "assistant", content: "Goodbye!" });
  });
});
