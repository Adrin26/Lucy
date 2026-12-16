"""Phase 1: build a LangChain chat model from settings.

Every chat model in LangChain (Ollama, Anthropic, OpenAI, ...) shares the same
interface, `BaseChatModel`. The rest of Lucy only uses that interface, so changing
provider means changing this one function (and one line in .env).
"""

from langchain_core.language_models import BaseChatModel

from lucy.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or get_settings()

    match settings.provider:
        case "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=settings.model,
                base_url=settings.ollama_host,
                temperature=settings.temperature,
                num_predict=settings.max_tokens,
                num_ctx=settings.context_window,
                client_kwargs={"timeout": settings.timeout},
            )
        # To add a hosted provider later:
        #   1. `uv add langchain-anthropic`
        #   2. add "anthropic" to Settings.provider
        #   3. case "anthropic": return ChatAnthropic(model=settings.model, ...)
        case _:
            raise ValueError(f"Unknown provider: {settings.provider}")
