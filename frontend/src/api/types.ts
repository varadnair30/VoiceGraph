// The events the backend streams for one turn (backend/app/api/events.py).

export type Proposal = {
  question: string;
  query: string;
  attempts: number;
  proposal: string;
};

export type Timing = { seconds: number; runs: number };

export type FinalEvent = {
  type: "final";
  answer: string;
  question: string;
  clarification: boolean;
  search_query: string;
  retrieval_retries: number;
  generation_retries: number;
  sources: string[];
  chunks: number;
  from_web: boolean;
  grounded: boolean | null;
  critique: string;
  timings: Record<string, Timing>;
  time_to_first_token: number | null;
};

export type NodeEvent = {
  type: "node";
  node: string;
  // node-specific details, e.g. {relevant, of} for grade_documents
  [detail: string]: unknown;
};

export type StreamEvent =
  | { type: "thread"; thread_id: string }
  | NodeEvent
  | { type: "token"; text: string }
  | { type: "answer_retracted"; critique: string }
  | { type: "unverified"; critique: string }
  | ({ type: "interrupt"; proposal: Proposal } & Partial<Pick<FinalEvent, "timings" | "time_to_first_token">>)
  | FinalEvent
  | { type: "error"; error: string; message: string };

export type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  // only for answers given in this browser session (a reloaded thread has text only)
  final?: FinalEvent;
  steps?: { node: string; label: string }[];
  retractions?: number;
  unverified?: boolean;
  error?: string;
};

export type ThreadSummary = {
  thread_id: string;
  title: string; // the name you gave it, else its first question
  renamed?: boolean;
  turns: number;
  updated_at: string | null;
};

export type BulkDeleteResult = {
  deleted: string[];
  skipped: { thread_id: string; code: string; message: string }[];
};

export type ThreadDetail = {
  thread_id: string;
  running: boolean;
  messages: { role: "user" | "assistant"; content: string }[];
  pending: Proposal | null;
  last: Omit<FinalEvent, "type" | "timings" | "time_to_first_token"> | null;
};

export type DocumentInfo = {
  name: string;
  size: number;
  parsed: boolean;
  pages: { full: number; degraded: number; deferred: number } | null;
  parsers: Record<string, number> | null;
  description: string;
  user_description: string | null;
  description_matches: boolean | null;
  description_note: string;
  warnings?: string[];
};

export type ProgressEvent = {
  stage: "parsing" | "describing" | "embedding" | "done";
  file?: string;
  done?: number;
  total?: number;
  chunks?: number;
  added?: number;
  removed?: number;
  at: number;
};
