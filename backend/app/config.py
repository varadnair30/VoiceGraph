"""Application settings — pydantic-settings pattern (same as InsureCo).

Values are read from environment variables and/or a local `.env` file.
Entrypoints (scripts, tests, FastAPI later) should call `load_dotenv()`
BEFORE importing graph code so LangSmith tracing env vars are visible
to langchain-core at import time.
"""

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

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "voicegraph"


settings = Settings()
