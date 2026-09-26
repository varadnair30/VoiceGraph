# Agentic RAG

Classic retrieval-augmented generation is linear: a question is embedded,
similar chunks are fetched from a vector store, and a model generates an
answer conditioned on those chunks. It fails silently when retrieval is poor,
because the generator has no way to ask for better context.

Agentic RAG wraps retrieval in a self-correcting loop. A grader node scores
each retrieved document for relevance to the question. If documents are
irrelevant, a query-rewriting node transforms the question into a better
search phrase, and the graph loops back to retrieve again. A retry counter
in state caps the loop so it always terminates. This pattern is known as
Corrective RAG, or CRAG.

A second pattern, Self-RAG, adds reflection on the generated answer: a critic
checks whether the answer is grounded in the retrieved documents and actually
addresses the question. If not, the graph regenerates. When local retrieval
fails even after rewrites, a well-designed system falls back to an external
source such as web search, ideally after asking a human for permission.

Good agentic RAG systems cite their sources, refuse honestly when context is
insufficient, and log per-step decisions so every correction is inspectable
in a trace.
