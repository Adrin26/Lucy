"""Phase 7: supervisor and specialists, with fake models (no Ollama)."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from test_apps import Scripted, call
from test_graph import CREATE, TODAY, FakeStructured, go, plan

from lucy.config import Settings
from lucy.graph.build import build_graph
from lucy.graph.memory_guard import NOT_SAVED
from lucy.graph.planner import TaskPlan
from lucy.graph.router import router_input
from lucy.graph.run import resume, send
from lucy.graph.specialists import NAMES, build_specialists
from lucy.graph.supervisor import (
    Check,
    Plan,
    Step,
    combine,
    condition_of,
    merge,
    plan_steps,
    step_input,
)
from lucy.graph.tasks_flow import build_tasks_flow
from lucy.memory import long_term
from lucy.memory.storage import open_memory
from lucy.memory.tools import LucyContext
from lucy.tasks.store import open_tasks
from lucy.tools import calculator


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, user_id="tester")


@pytest.fixture
def stores(settings):
    with open_memory(settings) as memory, open_tasks(settings) as tasks:
        yield settings, memory, tasks


class Recorder:
    """A fake specialist that answers with fixed text and records what it was given."""

    def __init__(self, answer: str):
        self.answer, self.seen = answer, []

    def runnable(self):
        def run(state):
            self.seen.append(state["messages"])
            return {"messages": [*state["messages"], AIMessage(self.answer)]}

        return RunnableLambda(run)


def graph_with(stores, fake, **overrides):
    settings, memory, tasks = stores
    recorders = {name: Recorder(f"{name} answer") for name in NAMES}
    specialists = {name: r.runnable() for name, r in recorders.items()} | overrides
    g = build_graph(
        None,
        structured_model=fake,
        memory=memory,
        tasks=tasks,
        specialists=specialists,
        today=lambda: TODAY,
        settings=settings,
    )
    return g, recorders


def ask(g, text, **kw):
    return send(g, text, thread_id="t", user_id="tester", **kw)


# ---------- the plan ----------


def test_merge_joins_neighbours_of_the_same_specialist():
    steps = [Step(agent="tasks", task="add milk"), Step(agent="tasks", task="add eggs")]
    assert merge(steps) == [Step(agent="tasks", task="add milk Also: add eggs")]
    mixed = [Step(agent=a, task=a) for a in ("research", "apps", "research")]
    assert [s.agent for s in merge(mixed)] == ["research", "apps", "research"]
    assert len(merge([Step(agent=a, task="x") for a in NAMES * 2])) == 4  # capped


def test_unusable_plan_becomes_one_chat_step():
    fake = FakeStructured(steps=[ValueError("bad json"), Plan(steps=[])])
    llm = fake.with_structured_output(Plan)
    for _ in range(2):
        assert plan_steps(llm, [HumanMessage("hm")]) == [Step(agent="chat", task="hm")]


def test_context_isolation():
    talk = [HumanMessage("old topic"), AIMessage("reply"), HumanMessage("now")]
    step = Step(agent="apps", task="Book futsal Saturday 5pm if dry")
    assert step_input(step, 0, 1, talk, []) == talk  # single step: the conversation
    done = [{"agent": "research", "answer": "Saturday: heavy rain"}]
    [only] = step_input(step, 1, 2, talk, done)  # multi-step: own task + earlier answers
    assert "old topic" not in only.content and "now" not in only.content
    assert (
        only.content.startswith("Book futsal") and "research: Saturday: heavy rain" in only.content
    )


def test_combine_records_who_answered():
    reply = combine([{"agent": "research", "answer": "Rain."}, {"agent": "apps", "answer": ""}])
    assert reply.content == "Rain." and reply.name == "apps"
    follow_up = [HumanMessage("book"), reply, HumanMessage("ok")]
    assert "from apps" in router_input(follow_up)


# ---------- the graph ----------


def test_multi_step_passes_answers_forward(stores):
    g, rec = graph_with(stores, FakeStructured(steps=[go("research", "apps")]))
    turn = ask(g, "check the weather and book if dry")
    assert turn.nodes == ["supervisor", "research", "apps", "finish"]
    assert turn.answer == "research answer\n\napps answer"
    [apps_input] = rec["apps"].seen[0]
    assert "research: research answer" in apps_input.content
    saved = g.get_state({"configurable": {"thread_id": "t"}}).values["messages"]
    assert [m.type for m in saved] == ["human", "ai"]  # specialists' work stays inside


def conditional(condition: str) -> Plan:
    return Plan(
        steps=[
            Step(agent="research", task="Will it rain on Sunday?"),
            Step(agent="apps", task="Book a jog on Sunday at 7am", condition=condition),
        ]
    )


def test_unmet_condition_skips_the_step(stores):
    fake = FakeStructured(
        steps=[conditional("it will be dry on Sunday")],
        checks=[Check(reason="The forecast says 99% rain.", met=False)],
    )
    g, rec = graph_with(stores, fake)
    turn = ask(g, "if it's dry on Sunday book a jog")
    assert rec["apps"].seen == []  # never even started
    assert turn.answer.endswith(
        "Not done: Book a jog on Sunday at 7am. The forecast says 99% rain."
    )
    assert "research: research answer" in str(fake.calls[Check][0])  # judged on results


def test_met_condition_runs_the_step(stores):
    fake = FakeStructured(
        steps=[conditional("it will be dry on Sunday")],
        checks=[Check(reason="Sunny all day.", met=True)],
    )
    g, rec = graph_with(stores, fake)
    assert ask(g, "if dry book a jog").answer == "research answer\n\napps answer"
    assert len(rec["apps"].seen) == 1


def test_condition_written_into_the_task_is_found():
    """What qwen2.5 really does: no `condition`, an "if" in the task."""
    step = Step(agent="apps", task="Book a jog on Sunday at 7am if it will not rain.")
    assert condition_of(step, 1) == step.task
    assert condition_of(step, 0) is None  # nothing earlier to judge it by
    assert condition_of(Step(agent="apps", task="Book a jog"), 1) is None


def test_merge_keeps_conditional_steps_apart():
    steps = [
        Step(agent="apps", task="book a"),
        Step(agent="apps", task="book b", condition="it is dry"),
    ]
    assert len(merge(steps)) == 2


def test_only_skips_the_supervisor(stores):
    g, rec = graph_with(stores, FakeStructured())  # no plans: calling it would fail
    assert ask(g, "12 times 7", only="research").answer == "research answer"
    assert rec["chat"].seen == []


def test_approval_in_a_later_step_does_not_rerun_earlier_steps(stores):
    settings, memory, tasks = stores
    fake = FakeStructured(steps=[go("notes", "tasks")], plans=[plan(CREATE)])
    flow = build_tasks_flow(fake.with_structured_output(TaskPlan), tasks, lambda: TODAY)
    g, rec = graph_with(stores, fake, tasks=flow)
    turn = ask(g, "when is road tax due in my notes? add a task")
    assert turn.approval["actions"] == ['Create task "Renew road tax", due Mon 01 Mar 2027']
    done = resume(g, {"decision": "approve"}, thread_id="t", user_id="tester")
    assert len(rec["notes"].seen) == 1  # finished steps are not run again on resume
    assert done.answer.startswith("notes answer\n\nDone:")
    assert [t.title for t in tasks.list_tasks()] == ["Renew road tax"]


# ---------- each specialist alone ----------


def specialists_for(stores, model):
    settings, memory, tasks = stores
    return build_specialists(
        model,
        model,
        memory=memory,
        tasks=tasks,
        settings=settings,
        today=lambda: TODAY,
        research_tools=[calculator],
    )


def run_alone(specialist, text, memory):
    out = specialist.invoke(
        {"messages": [HumanMessage(text)]},
        {"configurable": {"thread_id": "solo"}},
        context=LucyContext(user_id="tester"),
    )
    return out["messages"][-1].content


def test_chat_specialist_remembers(stores):
    model = Scripted(replies=[call("remember", fact="Prefers tea"), AIMessage("Noted.")], seen=[])
    chat = specialists_for(stores, model)["chat"]
    assert run_alone(chat, "I prefer tea", stores[1]) == "Noted."
    assert [f.text for f in long_term.list_facts(stores[1].store, "tester")] == ["Prefers tea"]
    prompt = model.seen[0][0].content
    assert "remember" in prompt and "Fri 2026-12-18" in prompt  # its own prompt + dates


def test_research_specialist_calculates(stores):
    model = Scripted(replies=[call("calculator", expression="12*7"), AIMessage("84")], seen=[])
    research = specialists_for(stores, model)["research"]
    assert run_alone(research, "12 times 7", stores[1]) == "84"
    assert model.seen[1][-1].content == "84"  # the tool's real result went back to the model


def test_specialists_get_only_their_own_tools(stores):
    model = Scripted(replies=[], seen=[])
    built = specialists_for(stores, model)

    def tool_names(agent):
        return sorted(n for n in agent.get_graph().nodes if n == "tools") and sorted(
            agent.nodes["tools"].bound.tools_by_name
        )

    assert tool_names(built["research"]) == ["calculator"]
    assert tool_names(built["chat"]) == [
        "forget",
        "get_current_datetime",
        "list_tasks",
        "remember",
    ]


@pytest.mark.parametrize(
    "claim", ["I've noted that you're now vegetarian.", "Noted.", "I'll keep that in mind."]
)
def test_claimed_memory_becomes_a_real_one(stores, claim):
    """Phase 8 held-out set: "I've noted that", with nothing saved."""
    replies = [AIMessage(claim), call("remember", fact="Is vegetarian"), AIMessage(claim)]
    model = Scripted(replies=replies, seen=[])
    chat = specialists_for(stores, model)["chat"]
    assert run_alone(chat, "I'm vegetarian now", stores[1]) == claim
    assert [f.text for f in long_term.list_facts(stores[1].store, "tester")] == ["Is vegetarian"]


def test_claim_that_stays_false_is_corrected(stores):
    model = Scripted(replies=[AIMessage("I've saved it."), AIMessage("Yes, saved!")], seen=[])
    answer = run_alone(specialists_for(stores, model)["chat"], "I'm vegetarian now", stores[1])
    assert answer == f"I've saved it.\n{NOT_SAVED}"


@pytest.mark.parametrize(
    ("user", "reply"),
    [
        ("What have you saved about me?", "I have saved that you like tea."),
        ("Remember my PIN is 1", "I have not saved it: that is a secret."),
        ("I'm tired", "I hope you get some rest."),
    ],
)
def test_no_push_without_a_claim(stores, user, reply):
    model = Scripted(replies=[AIMessage(reply)], seen=[])  # a second call would fail
    assert run_alone(specialists_for(stores, model)["chat"], user, stores[1]) == reply
