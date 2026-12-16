"""Typed settings, loaded from environment variables and the .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="LUCY_", extra="ignore", populate_by_name=True
    )

    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    max_tokens: int = Field(default=16000, gt=0)

    # Read without the LUCY_ prefix. Empty means: let the SDK find credentials
    # (for example an `ant auth login` profile).
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")


@lru_cache
def get_settings() -> Settings:
    return Settings()
