import pytest
from pydantic import ValidationError

from lucy.config import Settings


def test_defaults(monkeypatch):
    for var in ("LUCY_MODEL", "LUCY_EFFORT", "LUCY_MAX_TOKENS", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.model == "claude-opus-5-5"
    assert s.effort == "medium"
    assert s.anthropic_api_key is None


def test_env_override(monkeypatch):
    monkeypatch.setenv("LUCY_EFFORT", "low")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    s = Settings(_env_file=None)
    assert s.effort == "low"
    assert s.anthropic_api_key.get_secret_value() == "test-key"
    assert "test-key" not in repr(s)  # secrets never print


def test_invalid_effort(monkeypatch):
    monkeypatch.setenv("LUCY_EFFORT", "turbo")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
