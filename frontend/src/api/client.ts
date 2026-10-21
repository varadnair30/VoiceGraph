import { readSSE } from "./sse";
import type { BulkDeleteResult, DocumentInfo, ProgressEvent, StreamEvent, ThreadDetail, ThreadSummary } from "./types";

export const API = "/api";

/** The backend's errors: {"detail": {"code", "message"}} (backend/app/api/server.py). */
export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

async function fail(response: Response): Promise<never> {
  let code = "http_error";
  let message = `${response.status} ${response.statusText}`;
  try {
    const body = await response.json();
    if (body?.detail?.code) ({ code, message } = body.detail);
    else if (typeof body?.detail === "string") message = body.detail;
  } catch {
    // not JSON — keep the status line
  }
  throw new ApiError(response.status, code, message);
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init);
  if (!response.ok) await fail(response);
  return response.json() as Promise<T>;
}

/** POST that answers with an SSE stream of turn events. */
export async function streamTurn(
  path: string,
  body: object,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(API + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) await fail(response);
  if (!response.body) throw new ApiError(0, "no_stream", "The server sent no stream.");
  for await (const message of readSSE(response.body)) {
    onEvent(JSON.parse(message.data) as StreamEvent);
  }
}

export const ask = (question: string, threadId: string | null, onEvent: (e: StreamEvent) => void) =>
  streamTurn("/chat", { question, thread_id: threadId }, onEvent);

export const answerGate = (threadId: string, approved: boolean, onEvent: (e: StreamEvent) => void) =>
  streamTurn(`/threads/${threadId}/resume`, { approved }, onEvent);

export const listThreads = () => json<{ threads: ThreadSummary[] }>("/threads").then((r) => r.threads);
export const getThread = (id: string) => json<ThreadDetail>(`/threads/${id}`);
export const deleteThread = (id: string) => json<{ deleted: string }>(`/threads/${id}`, { method: "DELETE" });

/** Several at once; busy or unknown ones come back in `skipped`, not as an error. */
export const deleteThreads = (ids: string[]) =>
  json<BulkDeleteResult>("/threads/delete", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ thread_ids: ids }),
  });

/** null or "" goes back to the automatic title (the first question). */
export const renameThread = (id: string, title: string | null) =>
  json<{ thread_id: string; title: string; renamed: boolean }>(`/threads/${id}`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ title }),
  });

export const listDocuments = () => json<{ documents: DocumentInfo[] }>("/documents").then((r) => r.documents);

export function uploadDocument(file: File, description: string): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  if (description.trim()) form.append("description", description.trim());
  return json<DocumentInfo>("/documents", { method: "POST", body: form });
}

export const deleteDocument = (name: string) =>
  json<{ deleted: string }>(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });

export const describeDocument = (name: string, description: string) =>
  json<DocumentInfo>(`/documents/${encodeURIComponent(name)}/description`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ description }),
  });

/** Live ingestion progress (GET /documents/progress). Returns a close function. */
export function watchProgress(onEvent: (event: ProgressEvent) => void): () => void {
  const source = new EventSource(`${API}/documents/progress`);
  source.addEventListener("progress", (message) => onEvent(JSON.parse((message as MessageEvent).data)));
  return () => source.close();
}
