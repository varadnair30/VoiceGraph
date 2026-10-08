import { useEffect, useRef, useState } from "react";
import { ApiError, deleteDocument, describeDocument, listDocuments, uploadDocument, watchProgress } from "../api/client";
import type { DocumentInfo, ProgressEvent } from "../api/types";

function size(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** One line of live ingestion progress (backend/app/api/progress.py). */
export function progressText(event: ProgressEvent): string {
  switch (event.stage) {
    case "parsing":
      return event.total && event.total > 1 ? `Reading pages ${event.done ?? 0} of ${event.total}` : "Reading…";
    case "describing":
      return "Summarising what it’s about…";
    case "embedding":
      return `Indexing ${event.chunks ?? 0} passages…`;
    case "done":
      return "Ready";
  }
}

export function DocumentsPanel({ onClose }: { onClose: () => void }) {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [progress, setProgress] = useState<Record<string, ProgressEvent>>({});
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [description, setDescription] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = () =>
    listDocuments()
      .then(setDocuments)
      .catch((error) => setMessage(error.message));

  useEffect(() => {
    refresh();
    // Live progress while this panel is open — also catches syncs started
    // elsewhere (a chat turn noticing a file dropped into data/).
    return watchProgress((event) => {
      if (event.stage === "done") {
        setProgress({});
        refresh();
      } else {
        setProgress((current) => ({ ...current, [event.file ?? ""]: event }));
      }
    });
  }, []);

  async function upload() {
    const file = fileInput.current?.files?.[0];
    if (!file) return;
    setBusy(true);
    setMessage(null);
    try {
      const result = await uploadDocument(file, description);
      const warnings = [...(result.warnings ?? [])];
      if (result.description_matches === false) warnings.push(result.description_note);
      setMessage(warnings.length ? warnings.join(" ") : `${result.name} is ready.`);
      setDescription("");
      if (fileInput.current) fileInput.current.value = "";
      refresh();
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function remove(name: string) {
    if (!confirm(`Remove ${name}? Its passages are deleted from the index too.`)) return;
    try {
      await deleteDocument(name);
      refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  async function editDescription(doc: DocumentInfo) {
    const text = prompt(`What is ${doc.name} about? (empty clears your description)`, doc.user_description ?? "");
    if (text === null) return;
    try {
      const result = await describeDocument(doc.name, text);
      if (result.description_matches === false) setMessage(result.description_note);
      refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : String(error));
    }
  }

  const active = Object.values(progress);

  return (
    <aside className="documents" aria-label="Your documents">
      <header>
        <h2>Your documents</h2>
        <button className="icon" aria-label="Close" onClick={onClose}>
          ×
        </button>
      </header>

      <div className="upload">
        <input ref={fileInput} type="file" accept=".pdf,.docx,.doc,.pptx,.csv,.md,.txt" disabled={busy} />
        <input
          type="text"
          placeholder="What is it? (optional — helps the search)"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          disabled={busy}
        />
        <button className="primary" onClick={upload} disabled={busy}>
          {busy ? "Adding…" : "Add document"}
        </button>
      </div>

      {active.length > 0 && (
        <div className="progress-list" role="status" aria-live="polite">
          {active.map((event) => (
            <div key={event.file ?? "sync"} className="progress-item">
              <div className="small">
                {event.file ?? "All documents"} — {progressText(event)}
              </div>
              <progress
                max={event.stage === "parsing" ? event.total ?? 1 : undefined}
                value={event.stage === "parsing" ? event.done ?? 0 : undefined}
              />
            </div>
          ))}
        </div>
      )}

      {message && <p className="note">{message}</p>}

      {documents === null && <p className="muted">Loading…</p>}
      {documents?.length === 0 && <p className="muted">No documents yet. Add one above.</p>}
      <ul className="doc-list">
        {documents?.map((doc) => (
          <li key={doc.name}>
            <div className="doc-head">
              <strong className="ellipsis" title={doc.name}>
                {doc.name}
              </strong>
              <button className="icon" aria-label={`Remove ${doc.name}`} onClick={() => remove(doc.name)}>
                ×
              </button>
            </div>
            <div className="muted small">
              {size(doc.size)}
              {doc.pages && ` · ${doc.pages.full + doc.pages.degraded + doc.pages.deferred} pages`}
              {doc.pages && doc.pages.degraded + doc.pages.deferred > 0 &&
                ` (${doc.pages.degraded + doc.pages.deferred} read roughly — will retry)`}
              {!doc.parsed && " · not read yet"}
            </div>
            {doc.description && <p className="small">{doc.description}</p>}
            {doc.description_matches === false && <p className="small warn-text">{doc.description_note}</p>}
            <button className="link small" onClick={() => editDescription(doc)}>
              {doc.user_description ? "Edit your description" : "Describe it"}
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
