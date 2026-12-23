"""Phase 9: a chat model that survives short failures and says clearly when it cannot.

Three layers, for three kinds of failure:
1. retry with backoff: a short problem (a restart, a busy server);
2. fallback models: this model or this server is really broken;
3. circuit breaker: after some failures in a row, do not even try for a while. Without it,
   every user would wait for the full timeout during an outage.
"""

import logging
import threading
import time
from collections.abc import Callable

import httpx
import ollama
from langchain_core.outputs import ChatResult
from langchain_ollama import ChatOllama

log = logging.getLogger("lucy.model")

FAILURES_TO_OPEN = 3
OPEN_SECONDS = 30.0


class ModelOfflineError(ConnectionError):
    """No model could answer. Nothing is wrong with the request: try again later."""


class Breaker:
    """closed (normal) -> open (do not try) -> after OPEN_SECONDS, one try decides."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock, self.lock = clock, threading.Lock()
        self.failures, self.opened = 0, 0.0

    def allows(self) -> bool:
        with self.lock:
            if self.failures < FAILURES_TO_OPEN:
                return True
            if self.clock() - self.opened < OPEN_SECONDS:
                return False
            self.opened = self.clock()  # this caller tries; the others keep waiting
            return True

    def record(self, ok: bool) -> None:
        with self.lock:
            self.failures = 0 if ok else self.failures + 1
            if self.failures >= FAILURES_TO_OPEN:
                self.opened = self.clock()


_breakers: dict[tuple[str, str], Breaker] = {}  # per (server, model), for the whole process


def breaker_for(model: ChatOllama) -> Breaker:
    return _breakers.setdefault((model.base_url or "", model.model), Breaker())


def _temporary(error: Exception) -> bool:
    if isinstance(error, ollama.ResponseError):
        return error.status_code >= 500 or error.status_code == 429
    return isinstance(error, ConnectionError | httpx.TransportError | TimeoutError)


def _model_failed(error: Exception) -> bool:
    """Not an error in our own code. 404 = the model is not installed: no use to retry the
    same one, but another may work."""
    missing = isinstance(error, ollama.ResponseError) and error.status_code == 404
    return missing or _temporary(error)


class ResilientChatOllama(ChatOllama):
    """Used like any chat model: tools and structured output end in `_generate` too."""

    fallbacks: list[ChatOllama] = []
    waits: list[float] = [0.5, 2.0]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last: Exception | None = None
        for model in [self, *self.fallbacks]:
            breaker = breaker_for(model)
            if not breaker.allows():
                continue
            for wait in [*self.waits, None]:
                try:
                    result = ChatOllama._generate(model, messages, stop, run_manager, **kwargs)
                except Exception as e:
                    if not _model_failed(e):
                        raise
                    last = e
                    # A timeout already cost minutes: do not wait for a second one.
                    if wait is None or not _temporary(e) or isinstance(e, httpx.TimeoutException):
                        breaker.record(False)
                        log.warning(
                            "model failed", extra={"model": model.model, "error": type(e).__name__}
                        )
                        break
                    time.sleep(wait)
                else:
                    breaker.record(True)
                    if model is not self:
                        log.warning("fallback model answered", extra={"model": model.model})
                    return result
        missing = isinstance(last, ollama.ResponseError) and last.status_code == 404
        if missing and not self.fallbacks:
            raise last  # not installed: waiting does not help, and the CLI says what to do
        raise ModelOfflineError("the language model is not available") from last
