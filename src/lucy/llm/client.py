"""Phase 0: one raw call to Claude with the Anthropic SDK, no frameworks.

Read this file closely: LangChain (Phase 1) wraps exactly this request/response shape.
"""

from dataclasses import dataclass
from functools import lru_cache

import anthropic

from lucy.config import Settings, get_settings
from lucy.prompts import load_prompt

# Server-side fallback: if the model declines a request, the API retries it on a
# suitable fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class RefusalError(RuntimeError):
    """The model (and its fallbacks) declined the request."""


@dataclass(frozen=True)
class LucyReply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None


@lru_cache
def get_client() -> anthropic.Anthropic:
    settings = get_settings()
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    # api_key=None lets the SDK resolve credentials itself (env var or `ant auth login`).
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def ask(
    prompt: str,
    *,
    client: anthropic.Anthropic | None = None,
    settings: Settings | None = None,
) -> LucyReply:
    """Send one user message and return Lucy's text reply."""
    settings = settings or get_settings()
    client = client or get_client()

    response = client.beta.messages.create(
        model=settings.model,
        max_tokens=settings.max_tokens,
        system=load_prompt("system"),
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": settings.effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )

    # Always check why the model stopped before reading the content.
    if response.stop_reason == "refusal":
        raise RefusalError("The model declined this request.")

    # content is a list of blocks (thinking, text, ...). Keep only the text blocks.
    text = "".join(block.text for block in response.content if block.type == "text")
    return LucyReply(
        text=text,
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
    )
