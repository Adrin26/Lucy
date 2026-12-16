"""Unit tests for the LCEL chains. No Ollama needed: models are faked."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from lucy.chains import build_chat_chain, build_summarize_chain, build_todo_chain
from lucy.schemas import Summary, Task, TodoList


def fake_model(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(AIMessage(r) for r in replies))


class FakeStructuredModel:
    """Stands in for a chat model: with_structured_output() returns a fixed object
    and records the prompt it received."""

    def __init__(self, result):
        self.result, self.seen = result, []

    def with_structured_output(self, schema):
        assert isinstance(self.result, schema)

        def run(prompt_value):
            self.seen.append(prompt_value.to_messages())
            return self.result

        return RunnableLambda(run)


# ---- chat chain ----


def test_chat_chain_returns_string():
    chain = build_chat_chain(fake_model("Hi, I am Lucy"))
    assert chain.invoke({"input": "hello"}) == "Hi, I am Lucy"


def test_chat_chain_streams_chunks():
    chain = build_chat_chain(fake_model("one two three"))
    chunks = list(chain.stream({"input": "count"}))
    assert len(chunks) > 1
    assert "".join(chunks) == "one two three"


def test_chat_prompt_includes_system_history_and_input():
    chain = build_chat_chain(fake_model("ok"))
    prompt = chain.first  # the ChatPromptTemplate at the start of the chain
    history = [HumanMessage("my name is Adrin"), AIMessage("Nice to meet you")]
    messages = prompt.invoke({"history": history, "input": "what is my name?"}).to_messages()
    assert [m.type for m in messages] == ["system", "human", "ai", "human"]
    assert "Lucy" in messages[0].content
    assert messages[-1].content == "what is my name?"


# ---- structured chains ----


def test_summarize_chain_returns_summary():
    expected = Summary(title="T", summary="S", key_points=["a", "b", "c"])
    model = FakeStructuredModel(expected)
    result = build_summarize_chain(model).invoke({"text": "Some long article"})
    assert result == expected
    assert "Some long article" in model.seen[0][-1].content


def test_todo_chain_returns_todolist():
    expected = TodoList(tasks=[Task(title="Buy milk", priority="low")])
    model = FakeStructuredModel(expected)
    result = build_todo_chain(model).invoke({"text": "need milk at some point"})
    assert result.tasks[0].title == "Buy milk"
    assert model.seen[0][0].type == "system"
