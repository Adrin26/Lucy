"""Live tests against the real local model. Run with: uv run pytest -m live

They check behaviour loosely (shape, not exact words), because LLM output varies.
"""

import pytest

from lucy.chains import build_chat_chain, build_summarize_chain, build_todo_chain
from lucy.config import Settings
from lucy.llm.models import get_chat_model
from lucy.schemas import Summary, TodoList

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def model():
    # temperature 0 makes results as repeatable as possible
    return get_chat_model(Settings(temperature=0))


def test_chat(model):
    # Only check the chain works end to end. Whether the reply is *good* depends on
    # the persona and model; that is measured with evals in Phase 8, not unit tests.
    reply = build_chat_chain(model).invoke({"input": "Say hello."})
    assert isinstance(reply, str) and reply.strip()


def test_summarize(model):
    text = (
        "The city council approved a new bike lane on Jalan Ampang. Construction starts "
        "in March and ends in June. The project costs RM2 million and adds 5 km of lanes."
    )
    result = build_summarize_chain(model).invoke({"text": text})
    assert isinstance(result, Summary)
    assert result.key_points


def test_todo(model):
    notes = "need to buy milk, email Ali about the report by Friday, and maybe clean the car"
    result = build_todo_chain(model).invoke({"text": notes})
    assert isinstance(result, TodoList)
    assert len(result.tasks) >= 2
