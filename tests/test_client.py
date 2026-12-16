"""Unit tests for the LLM call. No network: the Anthropic client is faked."""

from types import SimpleNamespace

import pytest

from lucy.config import Settings
from lucy.llm.client import RefusalError, ask


class FakeClient:
    def __init__(self, response):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def make_response(stop_reason="end_turn", blocks=None):
    blocks = blocks or [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="text", text="Hello from Lucy"),
    ]
    return SimpleNamespace(
        content=blocks,
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


SETTINGS = Settings(_env_file=None, model="claude-opus-5-5", effort="medium", max_tokens=100)


def test_ask_returns_text_only():
    client = FakeClient(make_response())
    reply = ask("hi", client=client, settings=SETTINGS)
    assert reply.text == "Hello from Lucy"
    assert reply.output_tokens == 5


def test_ask_sends_expected_request():
    client = FakeClient(make_response())
    ask("hi", client=client, settings=SETTINGS)
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["output_config"] == {"effort": "medium"}
    assert "Lucy" in call["system"]


def test_refusal_raises():
    client = FakeClient(make_response(stop_reason="refusal", blocks=[]))
    with pytest.raises(RefusalError):
        ask("hi", client=client, settings=SETTINGS)
