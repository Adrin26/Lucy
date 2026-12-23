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


# ---- Phase 4: knowledge base (real nomic-embed-text embeddings) ----


@pytest.fixture(scope="module")
def kb_settings(tmp_path_factory):
    return Settings(data_dir=tmp_path_factory.mktemp("kb"), temperature=0)


def test_knowledge_retrieval_gate(kb_settings):
    from pathlib import Path

    from lucy.knowledge.index import open_knowledge

    examples = Path(__file__).parent.parent / "examples" / "knowledge"
    with open_knowledge(kb_settings) as kb:
        kb.ingest(examples)
        top = kb.search("When is my next car service due?")[0]
        assert top.document.metadata["source"].endswith("car.md")
        assert kb.search("WXY 1234")[0].document.metadata["source"].endswith("car.md")
        for unrelated in ["Who won the 2022 World Cup?", "What is my favourite colour?"]:
            assert kb.search(unrelated) == [], unrelated


def test_assistant_answers_from_notes(kb_settings):
    from lucy.agents.assistant import ask, build_assistant
    from lucy.knowledge.index import open_knowledge
    from lucy.knowledge.tool import make_knowledge_tool
    from lucy.memory.storage import open_memory
    from lucy.tools import ALL_TOOLS

    with open_memory(kb_settings) as memory, open_knowledge(kb_settings) as kb:
        tools = [*ALL_TOOLS, make_knowledge_tool(kb)]
        agent = build_assistant(get_chat_model(kb_settings), tools, memory, kb_settings, kb=kb)
        run = ask(
            agent,
            "Until when is my aircond compressor under warranty?",
            thread_id="t",
            user_id="me",
        )
        assert "2030" in run.answer


# ---------- Phase 5: graph ----------


def test_supervisor_dev_set():
    """Phase 7 goal: at least 90% of the dev set routed correctly (the held-out test set
    is scored by hand with `python -m lucy.evals routing --test`, not in CI)."""
    from lucy.evals import load, score
    from lucy.graph.supervisor import supervisor_eval

    result = score(load("routing_dev"), supervisor_eval(Settings()))
    wrong = [(c.text, got) for c, got, ok, _ in result["rows"] if not ok]
    assert result["all"] >= 0.9, wrong


def test_multi_step_notes_then_task(kb_settings):
    from lucy.assemble import open_lucy
    from lucy.graph.run import resume, send

    with open_lucy(kb_settings) as lucy:
        turn = send(
            lucy.graph,
            "When is my road tax due in my notes? Add a task to renew it, with a reminder "
            "a week before",
            thread_id="multi",
            user_id="me",
        )
        assert turn.approval, turn.answer
        assert "15 Mar 2027" in turn.approval["actions"][0]
        done = resume(lucy.graph, {"decision": "reject"}, thread_id="multi", user_id="me")
        assert "15 March 2027" in done.answer and "didn't change anything" in done.answer


def test_graph_create_task_flow(kb_settings):
    from lucy.assemble import open_lucy
    from lucy.graph.run import resume, send

    with open_lucy(kb_settings) as lucy:
        turn = send(
            lucy.graph,
            "Add a task to renew road tax, due 1 March 2027, and remind me a week before",
            thread_id="tasks",
            user_id="me",
        )
        assert turn.approval, turn.answer
        [line] = turn.approval["actions"]
        assert "road tax" in line.lower() and "01 Mar 2027" in line and "22 Feb 2027" in line
        assert lucy.tasks.list_tasks() == []

        done = resume(lucy.graph, {"decision": "approve"}, thread_id="tasks", user_id="me")
        assert "Added" in done.answer
        [task] = lucy.tasks.list_tasks()
        assert (task.due, task.remind_on) == ("2027-03-01", "2027-02-22")


# ---------- Phase 6: connected apps ----------


def test_find_slot_and_book_with_approval(tmp_path):
    """The Phase 6 goal, through the real MCP server."""
    from datetime import timedelta

    from lucy.assemble import open_lucy
    from lucy.calendar.store import open_calendar
    from lucy.dates import local_now
    from lucy.graph.run import resume, send

    settings = Settings(data_dir=tmp_path, mcp_config=tmp_path / "none.json")
    with open_lucy(settings) as lucy, open_calendar(settings) as cal:
        now = local_now()
        turn = send(
            lucy.graph,
            "Find a free slot Thursday and book 30 min with Ali",
            thread_id="t",
            user_id="me",
        )
        assert turn.approval, turn.answer
        [line] = turn.approval["actions"]
        assert "book_event" in line and "Ali" in line and "date: Thu" in line
        month = (now, now + timedelta(days=30))
        assert cal.between(*month) == []

        done = resume(lucy.graph, {"decision": "approve"}, thread_id="t", user_id="me")
        assert "[Booked #1" in done.answer
        [event] = cal.between(*month)
        assert event.start.weekday() == 3 and event.end - event.start == timedelta(minutes=30)
        assert "Ali" in event.attendees


def test_question_does_not_propose_a_booking(tmp_path):
    from lucy.assemble import open_lucy
    from lucy.graph.run import send

    settings = Settings(data_dir=tmp_path, mcp_config=tmp_path / "none.json")
    with open_lucy(settings) as lucy:
        for n, question in enumerate(["Am I free tomorrow afternoon?", "Is Friday at 3pm free?"]):
            turn = send(lucy.graph, question, thread_id=str(n), user_id="me")
            assert turn.approval is None, turn.approval
