"""Unit tests for the LLM call. No Ollama needed: the client is faked."""

from types import SimpleNamespace

import ollama
import pytest

from lucy.config import Settings
from lucy.llm.client import LLMUnavailableError, ask

SETTINGS = Settings(_env_file=None, model="llama3.2:latest", temperature=0.5, max_tokens=100)


def make_response(text="Hello from Lucy", done_reason="stop"):
    return SimpleNamespace(
        message=SimpleNamespace(role="assistant", content=text),
        model="llama3.2:latest",
        prompt_eval_count=10,
        eval_count=5,
        done_reason=done_reason,
        total_duration=2_000_000_000,
    )


class FakeClient:
    def __init__(self, response=None, error=None):
        self.calls, self._response, self._error = [], response, error

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def test_ask_returns_reply():
    reply = ask("hi", client=FakeClient(make_response()), settings=SETTINGS)
    assert reply.text == "Hello from Lucy"
    assert (reply.input_tokens, reply.output_tokens) == (10, 5)
    assert reply.seconds == 2.0


def test_ask_sends_expected_request():
    client = FakeClient(make_response())
    ask("hi", client=client, settings=SETTINGS)
    call = client.calls[0]
    assert call["model"] == "llama3.2:latest"
    assert call["messages"][0]["role"] == "system" and "Lucy" in call["messages"][0]["content"]
    assert call["messages"][1] == {"role": "user", "content": "hi"}
    assert call["options"]["temperature"] == 0.5
    assert call["options"]["num_predict"] == 100


def test_ollama_not_running():
    client = FakeClient(error=ConnectionError("refused"))
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        ask("hi", client=client, settings=SETTINGS)


def test_model_not_installed():
    client = FakeClient(error=ollama.ResponseError("model not found", status_code=404))
    with pytest.raises(LLMUnavailableError, match="ollama pull"):
        ask("hi", client=client, settings=SETTINGS)
