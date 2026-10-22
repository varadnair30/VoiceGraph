import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

// A fake backend: each POST answers with a scripted SSE stream.
function sse(events: object[], hold?: Promise<void>): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      for (const [i, event] of events.entries()) {
        if (hold && i === 2) await hold; // pause mid-stream so the status line can be seen
        const type = (event as { type: string }).type;
        controller.enqueue(encoder.encode(`event: ${type}\r\ndata: ${JSON.stringify(event)}\r\n\r\n`));
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

const json = (body: object, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const FINAL = {
  type: "final",
  answer: "Employees get 12 days of casual leave [1].",
  question: "q",
  clarification: false,
  search_query: "q",
  retrieval_retries: 0,
  generation_retries: 0,
  sources: ["leave_policy.pdf"],
  chunks: 1,
  from_web: false,
  grounded: true,
  critique: "",
  timings: { retrieve: { seconds: 0.3, runs: 1 }, generate: { seconds: 1.2, runs: 1 } },
  time_to_first_token: 1.4,
};

let routes: Record<string, () => Response>;
const calls: string[] = [];

beforeEach(() => {
  calls.length = 0;
  routes = { "GET /api/threads": () => json({ threads: [] }) };
  try {
    localStorage.clear();
  } catch {
    /* no storage */
  }
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const key = `${init?.method ?? "GET"} ${url}`;
      calls.push(key);
      const route = routes[key];
      if (!route) throw new Error(`unexpected request ${key}`);
      return route();
    }),
  );
  Element.prototype.scrollIntoView = vi.fn();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the chat", () => {
  it("shows what it's doing, then the answer with its sources and check", async () => {
    let release!: () => void;
    const hold = new Promise<void>((resolve) => (release = resolve));
    routes["POST /api/chat"] = () =>
      sse(
        [
          { type: "thread", thread_id: "t1" },
          { type: "node", node: "contextualize_question", clarify: false, small_talk: false, rewritten: false },
          { type: "node", node: "retrieve", chunks: 4, query: "q" },
          { type: "token", text: "Employees get 12 days" },
          FINAL,
        ],
        hold,
      );
    render(<App />);
    await userEvent.type(screen.getByLabelText("Your question"), "How much casual leave?{Enter}");

    expect(await screen.findByRole("status")).toHaveProperty("textContent", "Searching your documents…");
    release();
    expect(await screen.findByText("Employees get 12 days of casual leave [1].")).toBeTruthy();
    expect(screen.getByText("Checked against your documents")).toBeTruthy();
    expect(screen.getByText("leave_policy.pdf")).toBeTruthy();
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("asks before searching the web, and resumes on Yes", async () => {
    routes["POST /api/chat"] = () =>
      sse([
        { type: "thread", thread_id: "t1" },
        { type: "interrupt", proposal: { question: "q", query: "q", attempts: 3, proposal: "Should I search the web for “q”?" } },
      ]);
    routes["POST /api/threads/t1/resume"] = () =>
      sse([
        { type: "thread", thread_id: "t1" },
        { ...FINAL, answer: "According to a web search, it's Canberra.", from_web: true, sources: ["web: https://example.org/au"] },
      ]);
    render(<App />);
    await userEvent.type(screen.getByLabelText("Your question"), "Capital of Australia?{Enter}");

    await userEvent.click(await screen.findByRole("button", { name: "Yes, search the web" }));
    expect(await screen.findByText("According to a web search, it's Canberra.")).toBeTruthy();
    expect(screen.getByText("From a web search")).toBeTruthy();
    expect(screen.getByRole("link", { name: "example.org" })).toBeTruthy();
    await waitFor(() => expect(calls).toContain("POST /api/threads/t1/resume"));
    expect(screen.queryByRole("button", { name: "Yes, search the web" })).toBeNull();
    // The question and the reply stay in the conversation once answered.
    expect(screen.getByText("Should I search the web for “q”?")).toBeTruthy();
    expect(screen.getByText("Yes, search the web")).toBeTruthy();
  });

  it("explains a server that can't be reached", async () => {
    routes["GET /api/threads"] = () => json({ detail: "down" }, 502);
    render(<App />);
    expect(await screen.findByText("Can’t reach the VoiceGraph server. Is it running?")).toBeTruthy();
  });
});
