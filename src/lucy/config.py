"""Typed settings, loaded from environment variables and the .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LUCY_", extra="ignore")

    # Which backend builds the chat model (see lucy/llm/models.py).
    provider: Literal["ollama"] = "ollama"
    # Local model served by Ollama. Must appear in `ollama list`.
    model: str = "qwen2.5:7b"
    ollama_host: str = "http://localhost:11434"

    # 0 = focused and repeatable, ~1 = more creative.
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Upper limit on reply length (Ollama calls this `num_predict`).
    max_tokens: int = Field(default=1024, gt=0)
    # Context window in tokens (prompt + reply). Bigger uses more RAM.
    context_window: int = Field(default=8192, gt=0)
    # Seconds to wait for a reply. The first call is slower: the model loads into memory.
    timeout: float = Field(default=120.0, gt=0)

    # ---- Phase 3: memory ----
    # Where conversations and long-term memories are saved (git-ignored).
    data_dir: Path = Path("data")
    # Whose memories to use. One user for now; Phase 9 adds real accounts.
    user_id: str = "me"
    # Summarise older messages when a thread grows past this many tokens...
    summarize_after_tokens: int = Field(default=4000, gt=0)
    # ...and keep this many recent messages word for word.
    keep_recent_messages: int = Field(default=10, gt=0)

    # ---- Phase 4: knowledge (RAG) ----
    # Ollama embedding model. nomic-embed-text: small, fast, 8k-token input.
    embed_model: str = "nomic-embed-text"
    # nomic-embed-text was trained with these task prefixes; they improve search.
    embed_query_prefix: str = "search_query: "
    embed_document_prefix: str = "search_document: "
    # Chunk size in characters (~4 characters per token) and overlap between chunks.
    chunk_size: int = Field(default=800, gt=100)
    chunk_overlap: int = Field(default=120, ge=0)
    # How many chunks to give the model per search.
    retrieve_k: int = Field(default=4, gt=0)
    # Cosine similarity below this = "not relevant". Measured for nomic-embed-text:
    # relevant questions 0.61-0.82, unrelated 0.50-0.58 (docs/learn/phase-4-rag.md).
    min_score: float = Field(default=0.60, ge=0.0, le=1.0)
    # Search the notes for every user message in code, before the model runs
    # (the model can still call search_knowledge for more).
    auto_retrieve: bool = True

    # ---- Phase 6: connected apps (MCP) ----
    # Which MCP servers to connect to, and which of their tools may read or write.
    mcp_config: Path = Path("mcp.json")
    # Seconds to wait for a server to start, and for one tool call.
    mcp_start_timeout: float = Field(default=60.0, gt=0)
    mcp_call_timeout: float = Field(default=60.0, gt=0)

    # ---- Phase 8: traces ----
    # Save every run (steps, prompts, tools, times) in data/traces.sqlite, on this computer.
    trace: bool = True
    # Delete traces after this many days: they contain your messages as plain text.
    trace_days: int = Field(default=30, gt=0)

    # ---- Phase 9: the service (lucy serve) ----
    # Empty = SQLite in data_dir. For example postgresql://lucy:...@localhost:5432/lucy
    database_url: SecretStr | None = None
    # Empty = an embedded index in data_dir, for one process.
    qdrant_url: str | None = None
    # Empty = limits and locks in memory, for one process.
    redis_url: SecretStr | None = None
    # Signs the login tokens. At least 32 random characters.
    jwt_secret: SecretStr | None = None
    token_minutes: int = Field(default=60, gt=0)
    # A login in the browser lasts longer. A new password ends it at once.
    web_login_days: int = Field(default=7, gt=0)
    # Limits per user, so one person (or a stuck script) cannot use up everything.
    requests_per_minute: int = Field(default=20, gt=0)
    tokens_per_day: int = Field(default=500_000, gt=0)
    # Model runs at the same time, for all users. More only makes one GPU slower.
    max_runs: int = Field(default=2, gt=0)
    # Stop a run between two steps after this many seconds.
    run_timeout: float = Field(default=300.0, gt=0)
    # Users whose Lucy stays open (each has a calendar process of about 60 MB).
    max_open_users: int = Field(default=8, gt=0)
    # When the main model fails: other Ollama models, "name" or "name@http://host:11434".
    fallback_models: list[str] = []
    # Seconds to wait before the 2nd, 3rd... try of a model that does not answer.
    model_retry_waits: list[float] = [0.5, 2.0]

    # ---- Phase 10: Telegram (optional) ----
    # From @BotFather. Empty = no Telegram. Messages then pass through Telegram's servers.
    telegram_token: SecretStr | None = None

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "lucy.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
