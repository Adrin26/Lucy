"""Tests for the hand-written agent loop, with a scripted fake model."""

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from lucy.agents.manual import run_agent


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("boom")


class ScriptedModel:
    """Returns the given AIMessages in order and records what it was sent."""

    def __init__(self, *replies: AIMessage):
        self.replies, self.received, self.bound = list(replies), [], None

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.received.append(list(messages))
        return self.replies.pop(0)


def call(name, args, id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


def test_answers_directly_without_tools():
    model = ScriptedModel(AIMessage("Hello!"))
    run = run_agent(model, [add], "hi")
    assert run.answer == "Hello!"
    assert run.tool_calls == [] and model.bound == ["add"]


def test_runs_tool_and_feeds_result_back():
    model = ScriptedModel(call("add", {"a": 2, "b": 3}), AIMessage("The answer is 5."))
    run = run_agent(model, [add], "2+3?")
    assert run.answer == "The answer is 5."
    # the second model call saw the tool result, linked by tool_call_id
    last = model.received[1][-1]
    assert isinstance(last, ToolMessage) and last.content == "5" and last.tool_call_id == "c1"
    assert run.model_calls == 2 and len(run.tool_calls) == 1


def test_unknown_tool_is_reported_to_model():
    model = ScriptedModel(call("teleport", {}), AIMessage("I can't do that."))
    run_agent(model, [add], "beam me up")
    assert "no tool called 'teleport'" in model.received[1][-1].content


def test_tool_exception_does_not_crash():
    model = ScriptedModel(call("explode", {}), AIMessage("The tool failed."))
    run = run_agent(model, [explode], "go")
    assert "RuntimeError: boom" in model.received[1][-1].content
    assert run.answer == "The tool failed."


def test_step_limit_stops_a_looping_model():
    model = ScriptedModel(*[call("add", {"a": 1, "b": 1}, id=f"c{i}") for i in range(10)])
    run = run_agent(model, [add], "loop", max_steps=3)
    assert run.stopped_early and run.model_calls == 3


def test_history_is_sent():
    model = ScriptedModel(AIMessage("You are Adrin."))
    from langchain_core.messages import HumanMessage

    history = [HumanMessage("I am Adrin"), AIMessage("Hi Adrin")]
    run_agent(model, [add], "who am I?", history=history)
    types = [m.type for m in model.received[0]]
    assert types == ["system", "human", "ai", "human"]
