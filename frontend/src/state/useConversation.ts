import { useCallback, useEffect, useRef, useState } from "react";
import { answerGate, ApiError, ask, deleteThread, getThread, listThreads } from "../api/client";
import type { ChatMessage, StreamEvent, ThreadSummary } from "../api/types";
import { applyEvent, startTurn, type Turn } from "./turn";

const LAST_THREAD = "voicegraph:last-thread";

function remember(threadId: string | null) {
  try {
    if (threadId) localStorage.setItem(LAST_THREAD, threadId);
    else localStorage.removeItem(LAST_THREAD);
  } catch {
    // storage unavailable (private window): just don't remember
  }
}

function remembered(): string | null {
  try {
    return localStorage.getItem(LAST_THREAD);
  } catch {
    return null;
  }
}

/** The open conversation: its messages, the turn in progress, and the list of threads. */
export function useConversation() {
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [turn, setTurn] = useState<Turn | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const threadRef = useRef<string | null>(null);

  const refreshThreads = useCallback(() => {
    listThreads()
      .then(setThreads)
      .catch(() => setNotice("Can’t reach the VoiceGraph server. Is it running?"));
  }, []);

  const select = useCallback(async (id: string) => {
    setNotice(null);
    try {
      const thread = await getThread(id);
      threadRef.current = id;
      setThreadId(id);
      remember(id);
      setMessages(thread.messages);
      setTurn(
        thread.pending
          ? { ...startTurn(thread.pending.question, ""), phase: "paused", proposal: thread.pending }
          : thread.running
            ? startTurn("", "Still working on the last question…")
            : null,
      );
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        remember(null);
        return;
      }
      setNotice(error instanceof Error ? error.message : String(error));
    }
  }, []);

  useEffect(() => {
    refreshThreads();
    const last = remembered();
    if (last) select(last);
  }, [refreshThreads, select]);

  // A turn that was still running when the page loaded: poll until it lands.
  useEffect(() => {
    if (!turn || turn.phase !== "running" || turn.question || !threadId) return;
    const timer = setInterval(() => select(threadId), 2000);
    return () => clearInterval(timer);
  }, [turn, threadId, select]);

  /** Run one streamed request and fold its events into the turn. */
  const runTurn = useCallback(
    async (initial: Turn, request: (onEvent: (e: StreamEvent) => void) => Promise<void>) => {
      let current = initial;
      setTurn(current);
      try {
        await request((event) => {
          if (event.type === "thread") {
            threadRef.current = event.thread_id;
            setThreadId(event.thread_id);
            remember(event.thread_id);
          }
          current = applyEvent(current, event);
          setTurn(current);
        });
      } catch (error) {
        if (error instanceof ApiError && error.code === "pending_web_search" && threadRef.current) {
          await select(threadRef.current); // shows the gate this thread is waiting on
          return;
        }
        current = { ...current, phase: "error", status: "", error: error instanceof Error ? error.message : String(error) };
      }
      if (current.phase === "done" || current.phase === "error") {
        const done = current;
        setMessages((list) => [
          ...list,
          {
            role: "assistant",
            content: done.text,
            final: done.final ?? undefined,
            steps: done.steps,
            retractions: done.retractions,
            unverified: done.unverified,
            error: done.error ?? undefined,
          },
        ]);
        setTurn(null);
      } else if (current.phase === "running") {
        setTurn(null); // the stream ended without a verdict; reload shows what landed
      } else {
        setTurn(current); // paused at the gate
      }
      refreshThreads();
    },
    [refreshThreads, select],
  );

  const send = useCallback(
    (question: string) => {
      setNotice(null);
      setMessages((list) => [...list, { role: "user", content: question }]);
      return runTurn(startTurn(question), (onEvent) => ask(question, threadRef.current, onEvent));
    },
    [runTurn],
  );

  const answer = useCallback(
    (approved: boolean) => {
      const id = threadRef.current;
      if (!id || !turn?.proposal) return;
      const status = approved ? "Searching the web…" : "Writing the answer…";
      return runTurn(startTurn(turn.proposal.question, status), (onEvent) => answerGate(id, approved, onEvent));
    },
    [runTurn, turn],
  );

  const startNew = useCallback(() => {
    threadRef.current = null;
    setThreadId(null);
    remember(null);
    setMessages([]);
    setTurn(null);
    setNotice(null);
  }, []);

  const remove = useCallback(
    async (id: string) => {
      try {
        await deleteThread(id);
        if (id === threadRef.current) startNew();
        refreshThreads();
      } catch (error) {
        setNotice(error instanceof Error ? error.message : String(error));
      }
    },
    [refreshThreads, startNew],
  );

  const busy = turn?.phase === "running";
  return { threads, threadId, messages, turn, notice, busy, send, answer, select, startNew, remove, refreshThreads };
}
