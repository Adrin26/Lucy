"""Phase 0: one raw call to a local LLM (Ollama), no frameworks.

Read this file closely: LangChain (Phase 1) wraps exactly this request/response shape.
"""

from dataclasses import dataclass
from functools import lru_cache

import ollama

from lucy.config import Settings, get_settings
from lucy.prompts import load_prompt


class LLMUnavailableError(RuntimeError):
    """Ollama is not running, or the model is not installed."""


@dataclass(frozen=True)
class LucyReply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None  # "stop" = finished, "length" = hit max_tokens
    seconds: float


@lru_cache
def get_client() -> ollama.Client:
    settings = get_settings()
    return ollama.Client(host=settings.ollama_host, timeout=settings.timeout)


def ask(
    prompt: str,
    *,
    client: ollama.Client | None = None,
    settings: Settings | None = None,
) -> LucyReply:
    """Send one user message and return Lucy's text reply."""
    settings = settings or get_settings()
    client = client or get_client()

    # A chat is a list of messages. The model keeps no memory between calls:
    # to "remember", you send the whole list again (Phase 3).
    messages = [
        {"role": "system", "content": load_prompt("system")},
        {"role": "user", "content": prompt},
    ]

    try:
        response = client.chat(
            model=settings.model,
            messages=messages,
            options={
                "temperature": settings.temperature,
                "num_predict": settings.max_tokens,
                "num_ctx": settings.context_window,
            },
        )
    except ConnectionError as e:
        raise LLMUnavailableError(
            f"Cannot reach Ollama at {settings.ollama_host}. Start it with `ollama serve`."
        ) from e
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise LLMUnavailableError(
                f"Model '{settings.model}' is not installed. Run `ollama pull {settings.model}`."
            ) from e
        raise

    return LucyReply(
        text=response.message.content or "",
        model=response.model or settings.model,
        input_tokens=response.prompt_eval_count or 0,
        output_tokens=response.eval_count or 0,
        stop_reason=response.done_reason,
        seconds=(response.total_duration or 0) / 1e9,  # Ollama reports nanoseconds
    )
