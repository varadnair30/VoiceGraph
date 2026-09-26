"""Application settings — pydantic-settings pattern.

Values are read from environment variables and/or a local `.env` file.
Entrypoints (scripts, tests, FastAPI later) should call `load_dotenv()`
BEFORE importing graph code so LangSmith tracing env vars are visible
to langchain-core at import time.
"""

from typing import Literal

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


settings = Settings()
