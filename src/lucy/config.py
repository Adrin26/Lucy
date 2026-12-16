"""Typed settings, loaded from environment variables and the .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LUCY_", extra="ignore")

    # Which backend builds the chat model (see lucy/llm/models.py).
    provider: Literal["ollama"] = "ollama"
    # Local model served by Ollama. Must appear in `ollama list`.
    model: str = "llama3.2:latest"
    ollama_host: str = "http://localhost:11434"

    # 0 = focused and repeatable, ~1 = more creative.
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Upper limit on reply length (Ollama calls this `num_predict`).
    max_tokens: int = Field(default=1024, gt=0)
    # Context window in tokens (prompt + reply). Bigger uses more RAM.
    context_window: int = Field(default=8192, gt=0)
    # Seconds to wait for a reply. The first call is slower: the model loads into memory.
    timeout: float = Field(default=120.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
