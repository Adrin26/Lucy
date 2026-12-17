"""Memory tests: long-term facts, memory tools, SQLite persistence, and the
assistant graph with a scripted fake model. No Ollama needed."""

from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore

from lucy.agents.assistant import _this_turn, ask, build_assistant, build_system_prompt
from lucy.config import Settings
from lucy.memory import long_term
from lucy.memory.storage import list_threads, open_memory
from lucy.memory.tools import LucyContext, forget, remember

# ---------- long-term facts ----------


def test_add_list_delete_facts():
    store = InMemoryStore()
    a = long_term.add_fact(store, "u1", "Prefers meetings after 10am")
    long_term.add_fact(store, "u1", "Sister's name is Aina")
    long_term.add_fact(store, "u2", "Someone else's fact")
    assert [f.text for f in long_term.list_facts(store, "u1")] == [
        "Prefers meetings after 10am",
        "Sister's name is Aina",
    ]
    assert long_term.delete_fact(store, "u1", a.id)
    assert not long_term.delete_fact(store, "u1", "nope")
    assert len(long_term.list_facts(store, "u1")) == 1
    assert len(long_term.list_facts(store, "u2")) == 1  # users are separate


@pytest.mark.parametrize(
    "text",
    ["My bank PIN is 4821", "password is hunter2", "card 4111 1111 1111 1111", "", "x" * 400],
)
def test_check_fact_refuses_secrets_and_junk(text):
    assert long_term.check_fact(text) is not None


def test_check_fact_allows_normal_fact():
    assert long_term.check_fact("Likes nasi lemak") is None


# ---------- memory tools ----------


def runtime(store, user="u1"):
    return SimpleNamespace(store=store, context=LucyContext(user_id=user))


def test_remember_tool_saves_and_dedupes():
    store = InMemoryStore()
    assert remember.func("Likes teh tarik", runtime(store)).startswith("Saved")
    assert remember.func("likes teh tarik!", runtime(store)).startswith("Already remembered")
    assert len(long_term.list_facts(store, "u1")) == 1


def test_remember_tool_refuses_secret():
    store = InMemoryStore()
    assert remember.func("PIN is 4821", runtime(store)).startswith("Not saved")
    assert long_term.list_facts(store, "u1") == []


def test_forget_tool():
    store = InMemoryStore()
    fact = long_term.add_fact(store, "u1", "Likes durian")
    assert forget.func(f"[{fact.id}]", runtime(store)).startswith("Forgot")
    assert forget.func("missing", runtime(store)).startswith("Error")


def test_runtime_is_hidden_from_model_schema():
    props = remember.tool_call_schema.model_json_schema()["properties"]
    assert list(props) == ["fact"]


# ---------- prompt and helpers ----------


def test_system_prompt_lists_facts_with_ids():
    store = InMemoryStore()
    fact = long_term.add_fact(store, "u1", "Prefers meetings after 10am")
    prompt = build_system_prompt(long_term.list_facts(store, "u1"))
    assert f"[{fact.id}] Prefers meetings after 10am" in prompt
    assert "(nothing yet)" in build_system_prompt([])
    # automatic retrieval: notes found / nothing found / turned off
    assert "car.md" in build_system_prompt([], notes="[1] (source: car.md) ...")
    assert "nothing relevant was found" in build_system_prompt([], notes="")
    assert "knowledge base was searched" not in build_system_prompt([], notes=None)


def test_this_turn_returns_messages_after_last_question():
    msgs = [HumanMessage("a"), AIMessage("b"), HumanMessage("c"), AIMessage("d")]
    assert [m.content for m in _this_turn(msgs)] == ["d"]


# ---------- persistence + assistant graph ----------


class ScriptedChatModel(BaseChatModel):
    """A real BaseChatModel that replies from a script and records its inputs."""

    replies: list
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, summarize_after_tokens=100_000)


def test_facts_and_threads_survive_restart(settings):
    # --- first "app start": user states a preference, model calls remember ---
    model = ScriptedChatModel(
        replies=[
            AIMessage(
                "",
                tool_calls=[{"name": "remember", "args": {"fact": "Prefers 10am+"}, "id": "c1"}],
            ),
            AIMessage("Noted!"),
        ],
        seen=[],
    )
    with open_memory(settings) as memory:
        agent = build_assistant(model, [], memory, settings)
        run = ask(agent, "I prefer meetings after 10am", thread_id="main", user_id="me")
        assert run.answer == "Noted!"

    # --- second "app start": new connection, new thread ---
    model2 = ScriptedChatModel(replies=[AIMessage("How about 11am?")], seen=[])
    with open_memory(settings) as memory:
        assert list_threads(memory.checkpointer) == ["main"]
        agent = build_assistant(model2, [], memory, settings)
        ask(agent, "When should we meet?", thread_id="work", user_id="me")
        system = model2.seen[0][0]
        assert isinstance(system, SystemMessage) and "Prefers 10am+" in system.content
        # new thread: only the new question, no old messages
        assert [m.type for m in model2.seen[0]] == ["system", "human"]

    # --- third start: back on "main", the old conversation is loaded ---
    model3 = ScriptedChatModel(replies=[AIMessage("You said 10am.")], seen=[])
    with open_memory(settings) as memory:
        agent = build_assistant(model3, [], memory, settings)
        ask(agent, "What did I say?", thread_id="main", user_id="me")
        contents = [m.content for m in model3.seen[0]]
        assert "I prefer meetings after 10am" in contents and "Noted!" in contents
