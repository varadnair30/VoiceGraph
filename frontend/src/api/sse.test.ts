import { describe, expect, it } from "vitest";
import { readSSE } from "./sse";

function streamOf(...chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>) {
  const out = [];
  for await (const message of readSSE(stream)) out.push(message);
  return out;
}

describe("readSSE", () => {
  it("splits events across arbitrary chunk boundaries and CRLF line endings", async () => {
    const messages = await collect(
      streamOf('event: thread\r\ndata: {"type": "th', 'read"}\r\n\r\nevent: token\r\ndata: {"text": "Hi"}\r\n', "\r\n"),
    );
    expect(messages).toEqual([
      { event: "thread", data: '{"type": "thread"}' },
      { event: "token", data: '{"text": "Hi"}' },
    ]);
  });

  it("ignores comments/pings and keeps a final block without a trailing blank line", async () => {
    const messages = await collect(streamOf(": ping\n\nevent: final\ndata: {}"));
    expect(messages).toEqual([{ event: "final", data: "{}" }]);
  });
});
