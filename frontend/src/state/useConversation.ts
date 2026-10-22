import { useCallback, useEffect, useRef, useState } from "react";
import { answerGate, ApiError, ask, deleteThreads, getThread, listThreads, renameThread } from "../api/client";
import type { ChatMessage, StreamEvent, ThreadSummary } from "../api/types";
import type { VoiceEvent } from "../voice/voiceClient";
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

function answerMessage(turn: Turn): ChatMessage {
  return {
    role: "assistant",
    content: turn.text,
    final: turn.final ?? undefined,
    steps: turn.steps,
    retractions: turn.retractions,
    unverified: turn.unverified,
    error: turn.error ?? undefined,
  };
}

/** The open conversation: its messages, the turn in progress, and the list of threads. */
export function useConversation() {
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [turn, setTurnState] = useState<Turn | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const threadRef = useRef<string | null>(null);
  const turnRef = useRef<Turn | null>(null); // the live turn, for callbacks outside React's render
  const gateRef = useRef<Turn | null>(null); // the gate a spoken reply is answering

  const setTurn = useCallback((next: Turn | null) => {
    turnRef.current = next;
    setTurnState(next);
  }, []);

  const adoptThread = useCallback((id: string | null) => {
    threadRef.current = id;
    setThreadId(id);
    remember(id);
  }, []);

  const refreshThreads = useCallback(() => {
    listThreads()
      .then(setThreads)
      .catch(() => setNotice("Can’t reach the VoiceGraph server. Is it running?"));
  }, []);

  const select = useCallback(
    async (id: string) => {
      setNotice(null);
      try {
        const thread = await getThread(id);
        adoptThread(id);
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
    },
    [setTurn, adoptThread],
  );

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

  /** A turn reached an end: its answer joins the conversation (or it waits at the gate). */
  const settle = useCallback(
    (current: Turn) => {
      if (current.phase === "done" || current.phase === "error") {
        setMessages((list) => [...list, answerMessage(current)]);
        setTurn(null);
      } else if (current.phase === "paused") {
        setTurn(current);
      }
      refreshThreads();
    },
    [refreshThreads, setTurn],
  );

  /** Fold one event into the live turn. */
  const feed = useCallback(
    (event: StreamEvent) => {
      if (event.type === "thread") adoptThread(event.thread_id);
      const current = turnRef.current;
      if (!current) return;
      const next = applyEvent(current, event);
      if (next.phase === "running") setTurn(next);
      else settle(next);
    },
    [settle, setTurn, adoptThread],
  );

  /** Run one streamed HTTP request (a question, or a gate answer). */
  const runTurn = useCallback(
    async (initial: Turn, request: (onEvent: (e: StreamEvent) => void) => Promise<void>) => {
      setTurn(initial);
      try {
        await request(feed);
      } catch (error) {
        if (error instanceof ApiError && error.code === "pending_web_search" && threadRef.current) {
          await select(threadRef.current); // shows the gate this thread is waiting on
          return;
        }
        const current = turnRef.current ?? initial;
        settle({ ...current, phase: "error", status: "", error: error instanceof Error ? error.message : String(error) });
        return;
      }
      if (turnRef.current?.phase === "running") setTurn(null); // ended without a verdict
    },
    [feed, select, settle, setTurn],
  );

  const send = useCallback(
    (question: string) => {
      setNotice(null);
      setMessages((list) => [...list, { role: "user", content: question }]);
      return runTurn(startTurn(question), (onEvent) => ask(question, threadRef.current, onEvent));
    },
    [runTurn],
  );

  /** The web-search question becomes part of the conversation (it was only a
   * card): live, it vanished from the transcript once the next message came. */
  const keepProposal = useCallback((turn: Turn | null) => {
    if (!turn?.proposal || turn.proposalShown) return turn;
    const text = turn.proposal.proposal;
    setMessages((list) => [...list, { role: "assistant", content: text }]);
    return { ...turn, proposalShown: true };
  }, []);

  const answer = useCallback(
    (approved: boolean) => {
      const id = threadRef.current;
      const proposal = turnRef.current?.proposal;
      if (!id || !proposal) return;
      keepProposal(turnRef.current);
      setMessages((list) => [...list, { role: "user", content: approved ? "Yes, search the web" : "No" }]);
      const status = approved ? "Searching the web…" : "Writing the answer…";
      return runTurn(startTurn(proposal.question, status), (onEvent) => answerGate(id, approved, onEvent));
    },
    [keepProposal, runTurn],
  );

  /** Voice mode: the server's VoiceSession streams the same turn events. */
  const voiceEvent = useCallback(
    (event: VoiceEvent) => {
      if (event.type === "user") {
        const paused = turnRef.current?.phase === "paused" ? keepProposal(turnRef.current) : null;
        setMessages((list) => [...list, { role: "user", content: event.text }]);
        gateRef.current = paused;
        // A spoken reply to the gate resumes the paused turn; anything else starts a new one.
        setTurn(paused ? { ...paused, phase: "running", status: "Working…" } : startTurn(event.text));
        return;
      }
      if (event.type === "note") {
        setMessages((list) => [...list, { role: "assistant", content: event.text }]);
        // "Sorry, I didn't catch that…": still waiting at the gate — bring its card back.
        setTurn(event.kind === "reask" ? gateRef.current : null);
        return;
      }
      feed(event);
      if (event.type === "interrupt") {
        // Spoken: it's part of the conversation right away (the card just says "say yes or no").
        setTurn(keepProposal(turnRef.current));
      }
    },
    [feed, keepProposal, setTurn],
  );

  const startNew = useCallback(() => {
    adoptThread(null);
    setMessages([]);
    setTurn(null);
    setNotice(null);
  }, [setTurn, adoptThread]);

  /** Delete one or several conversations; anything in use is skipped and reported. */
  const remove = useCallback(
    async (ids: string[]) => {
      try {
        const result = await deleteThreads(ids);
        if (threadRef.current && result.deleted.includes(threadRef.current)) startNew();
        if (result.skipped.length) {
          const busy = result.skipped.filter((s) => s.code === "thread_busy").length;
          setNotice(
            busy
              ? `${busy} conversation${busy > 1 ? "s are" : " is"} still in use (an answer or a voice session) and ${busy > 1 ? "weren't" : "wasn't"} deleted.`
              : `${result.skipped.length} conversation${result.skipped.length > 1 ? "s were" : " was"} already gone.`,
          );
        }
        refreshThreads();
        return result;
      } catch (error) {
        setNotice(error instanceof Error ? error.message : String(error));
        return null;
      }
    },
    [refreshThreads, startNew],
  );

  /** Rename in place: the list keeps its order (only new messages move a conversation up). */
  const rename = useCallback(
    async (id: string, title: string | null) => {
      const name = title?.trim() || null;
      setThreads((list) => list.map((t) => (t.thread_id === id && name ? { ...t, title: name, renamed: true } : t)));
      try {
        const saved = await renameThread(id, name);
        setThreads((list) => list.map((t) => (t.thread_id === id ? { ...t, title: saved.title, renamed: saved.renamed } : t)));
      } catch (error) {
        setNotice(error instanceof Error ? error.message : String(error));
        refreshThreads(); // back to what the server has
      }
    },
    [refreshThreads],
  );

  const busy = turn?.phase === "running";
  return {
    threads,
    threadId,
    messages,
    turn,
    notice,
    busy,
    send,
    answer,
    select,
    startNew,
    remove,
    rename,
    refreshThreads,
    voiceEvent,
    adoptThread,
    setNotice,
  };
}
