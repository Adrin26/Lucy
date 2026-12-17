import pytest
from pydantic import ValidationError

from lucy.config import Settings


def test_defaults(monkeypatch):
    for var in ("LUCY_MODEL", "LUCY_OLLAMA_HOST", "LUCY_TEMPERATURE", "LUCY_MAX_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.model == "qwen2.5:7b"
    assert s.ollama_host == "http://localhost:11434"
    assert s.provider == "ollama"


def test_env_override(monkeypatch):
    monkeypatch.setenv("LUCY_MODEL", "llama3.2:latest")
    monkeypatch.setenv("LUCY_TEMPERATURE", "0.2")
    s = Settings(_env_file=None)
    assert s.model == "llama3.2:latest"
    assert s.temperature == 0.2


def test_invalid_temperature(monkeypatch):
    monkeypatch.setenv("LUCY_TEMPERATURE", "5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
