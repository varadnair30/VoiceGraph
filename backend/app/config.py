"""Application settings — pydantic-settings pattern.

Values are read from environment variables and/or a local `.env` file.
Entrypoints (scripts, tests, FastAPI later) should call `load_dotenv()`
BEFORE importing graph code so LangSmith tracing env vars are visible
to langchain-core at import time.
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore keys meant for later stages
    )

    # LLM
    openai_api_key: str = ""
    generation_model: str = "gpt-4o"       # answers (quality matters)
    grader_model: str = "gpt-4o-mini"      # graders/critics (cost pattern)
    embedding_model: str = "text-embedding-3-small"

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "voicegraph"

    # RAG (Stage 1)
    # Which Qdrant to use:
    #   "server" — Docker server only; fail loudly if it's down
    #   "local"  — embedded on-disk mode only (single process at a time)
    #   "auto"   — try the server, fall back to local with a warning
    qdrant_mode: Literal["auto", "server", "local"] = "auto"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "voicegraph_docs"
    qdrant_local_path: str = ".qdrant_local"  # embedded-mode fallback
    data_dir: str = "data"
    retrieval_k: int = 4

    # Document parsing (Stage 5b) — see app/rag/parsers/chain.py
    # Unstructured is the preferred parser for PDF/DOCX/PPTX/DOC when a
    # key is set; otherwise (or when it fails) local parsers take over.
    # Unstructured TRANSFORM (dashboard keys at transform.unstructured.io).
    unstructured_api_key: str = ""
    unstructured_api_url: str = ""  # empty = https://transform.unstructured.io
    unstructured_profile: str = ""  # empty = the service's default parsing profile
    parse_max_retries: int = Field(default=3, ge=0)  # per request, on 429/5xx/network
    parse_retry_minutes: int = Field(default=10, ge=0)  # cooldown before re-trying degraded pages
    ocr_dpi: int = Field(default=200, ge=72)  # render resolution for scanned pages
    parse_cache_dir: str = ".voicegraph/parse_cache"

    # Agentic RAG (Stage 2)
    # How many times transform_query may rewrite the search before the graph
    # gives up and answers honestly. LLMs grade; COUNTERS terminate — the
    # loop is bounded by this number, never by the model's judgment.
    max_retrieval_retries: int = Field(default=2, ge=0)
    # What data/ is about — transform_query rewrites vague questions INTO this
    # domain. Built automatically from the documents (app/rag/corpus.py) and
    # stored in corpus_file; setting CORPUS_DESCRIPTION overrides it verbatim.
    corpus_description: str = ""
    corpus_file: str = ".voicegraph/corpus.json"
    corpus_max_chars: int = Field(default=600, ge=100)  # longer is condensed by an LLM

    # Memory (Stage 3)
    # SQLite file for checkpoints (conversation state per thread_id).
    checkpoint_db: str = "checkpoints.db"
    # How many earlier exchanges (question + answer) the LLM sees. The full
    # history stays in the checkpoint; this only windows the PROMPT.
    history_turns: int = Field(default=3, ge=0)

    # Reflection (Stage 3b)
    # How many times generate may REWRITE an answer the critic found
    # ungrounded. Default 1: groundedness failures rarely fix themselves on
    # a third attempt, and every regeneration is a gpt-4o call against the
    # voice latency budget. Counters terminate, as in Stage 2.
    max_generation_retries: int = Field(default=1, ge=0)

    # Web-search fallback (Stage 4)
    # Without a key the human gate is OFF: the retrieval cap ends in the
    # honest refusal, exactly as before (proposing a search that can't run
    # would be worse than refusing).
    tavily_api_key: str = ""
    web_search_max_results: int = Field(default=3, ge=1)

    # API server (Stage 5)
    # Localhost by default: there's no auth yet, and every request spends
    # OpenAI/Tavily credit. Exposing it is a deliberate env change (Stage 8).
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    max_upload_mb: int = Field(default=25, ge=1)  # POST /documents size limit


settings = Settings()
