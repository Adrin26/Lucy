"""Typed settings, loaded from environment variables and the .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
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

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "lucy.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
