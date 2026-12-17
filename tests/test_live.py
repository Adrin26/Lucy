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


# ---- Phase 2: agents ----

from lucy.agents import manual, prebuilt  # noqa: E402
from lucy.tools import ALL_TOOLS  # noqa: E402


@pytest.mark.parametrize("engine", [manual, prebuilt], ids=["manual", "prebuilt"])
def test_agent_uses_calculator(model, engine):
    run = engine.run_agent(model, ALL_TOOLS, "What is 17.5% of 2340?")
    assert any(c["name"] == "calculator" for c in run.tool_calls)
    assert "409.5" in run.answer


@pytest.mark.parametrize("engine", [manual, prebuilt], ids=["manual", "prebuilt"])
def test_agent_weather_umbrella(model, engine):
    run = engine.run_agent(
        model,
        ALL_TOOLS,
        "What's the weather in Kuala Lumpur tomorrow, and should I bring an umbrella?",
    )
    assert any(c["name"] == "get_weather_forecast" for c in run.tool_calls)
    assert not run.stopped_early and run.answer.strip()


# ---- Phase 3: memory ----


def test_memory_survives_restart(tmp_path):
    from lucy.agents.assistant import ask, build_assistant
    from lucy.memory import long_term
    from lucy.memory.storage import open_memory
    from lucy.tools import ALL_TOOLS

    settings = Settings(data_dir=tmp_path, temperature=0)
    with open_memory(settings) as memory:
        agent = build_assistant(get_chat_model(settings), ALL_TOOLS, memory, settings)
        ask(agent, "Please remember: I prefer meetings after 10am.", thread_id="a", user_id="me")

    with open_memory(settings) as memory:
        facts = long_term.list_facts(memory.store, "me")
        assert any("10" in f.text for f in facts), facts
