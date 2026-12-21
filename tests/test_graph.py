"""Phase 5 task workflow and graph tests with fake models: no Ollama needed, fully deterministic."""

from collections import defaultdict
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from lucy.config import Settings
from lucy.dates import parse_date
from lucy.graph.build import build_graph
from lucy.graph.planner import (
    PlannedAction,
    TaskPlan,
    parse_reminder,
    to_actions,
    validate,
)
from lucy.graph.router import Route, route_message
from lucy.graph.run import pending_approval, resume, send
from lucy.graph.supervisor import Check, Plan, Step
from lucy.graph.tasks_flow import build_tasks_flow
from lucy.memory.storage import open_memory
from lucy.tasks.store import Task, TaskAction, TaskStore, open_tasks

TODAY = date(2026, 12, 17)  # a Thursday


class FakeStructured:
    """Stands in for `model.with_structured_output(Schema)`: returns scripted
    answers per schema and records what each call was given."""

    def __init__(self, **answers):
        self.answers = {
            Route: list(answers.get("routes", [])),
            TaskPlan: answers.get("plans", []),
            Plan: list(answers.get("steps", [])),
            Check: list(answers.get("checks", [])),
        }
        self.calls = defaultdict(list)

    def with_structured_output(self, schema, **_):
        def run(messages):
            self.calls[schema].append(messages)
            answer = self.answers[schema].pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        return RunnableLambda(run)


def go(*agents: str) -> Plan:
    """A supervisor answer: these specialists, in this order."""
    return Plan(steps=[Step(agent=a, task=f"task for {a}") for a in agents])


def worker(text):
    return RunnableLambda(lambda state: {"messages": [AIMessage(text)]})


def plan(*actions, question=None):
    return TaskPlan(thinking="test", actions=list(actions), question=question)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, user_id="tester")


def make(settings, fake, memory, tasks, apps=None):
    return build_graph(
        None,
        structured_model=fake,
        memory=memory,
        tasks=tasks,
        specialists={
            "chat": worker("chat answer"),
            "research": worker("research answer"),
            "notes": worker("notes answer"),
            "tasks": build_tasks_flow(fake.with_structured_output(TaskPlan), tasks, lambda: TODAY),
            "apps": apps or worker("apps answer"),
        },
        today=lambda: TODAY,
        settings=settings,
    )


def ask(graph, text, thread="t1"):
    return send(graph, text, thread_id=thread, user_id="tester")


def answer(graph, decision, thread="t1"):
    return resume(graph, decision, thread_id=thread, user_id="tester")


CREATE = PlannedAction(kind="create", title="Renew road tax", due_text="1 March 2027")


# ---------- routing ----------


def test_supervisor_sends_to_specialists(settings):
    fake = FakeStructured(steps=[go("chat"), go("notes")])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        g = make(settings, fake, mem, tasks)
        assert ask(g, "hi").answer == "chat answer"
        turn = ask(g, "when is my car service?")
        assert turn.answer == "notes answer"
        assert turn.nodes == ["supervisor", "notes", "finish"]


def test_router_falls_back_to_general_on_bad_output():
    fake = FakeStructured(routes=[ValueError("not json")])
    assert route_message(fake.with_structured_output(Route), []) == "general"


# ---------- approval ----------


def test_approve_creates_task(settings):
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(CREATE)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        g = make(settings, fake, mem, tasks)
        turn = ask(g, "add renew road tax due 1 March 2027")
        assert turn.answer is None  # paused
        assert turn.approval["actions"] == ['Create task "Renew road tax", due Mon 01 Mar 2027']
        assert tasks.list_tasks() == []  # nothing happens before approval

        done = answer(g, {"decision": "approve"})
        assert "Added task #1: Renew road tax" in done.answer
        [task] = tasks.list_tasks()
        assert (task.title, task.due) == ("Renew road tax", "2027-03-01")


def test_reject_changes_nothing(settings):
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(CREATE)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        g = make(settings, fake, mem, tasks)
        ask(g, "add renew road tax")
        assert answer(g, {"decision": "reject"}).answer == "OK, I didn't change anything."
        assert tasks.list_tasks() == []


def test_revise_replans_with_earlier_plan_and_feedback(settings):
    saturday = CREATE.model_copy(update={"due_text": "Saturday"})
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(CREATE), plan(saturday)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        g = make(settings, fake, mem, tasks)
        ask(g, "add renew road tax")
        again = answer(g, {"decision": "revise", "feedback": "make it Saturday"})
        assert again.approval["actions"] == ['Create task "Renew road tax", due Sat 19 Dec 2026']
        second_call = str(fake.calls[TaskPlan][1][-1])
        assert "You proposed: Create task" in second_call and "make it Saturday" in second_call
        answer(g, {"decision": "approve"})
        assert tasks.list_tasks()[0].due == "2026-12-19"


def test_approval_survives_restart(settings):
    """The pause lives in SQLite: a new process can answer it."""
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(CREATE)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        ask(make(settings, fake, mem, tasks), "add renew road tax")

    with open_memory(settings) as mem, open_tasks(settings) as tasks:  # "restart"
        g = make(settings, FakeStructured(), mem, tasks)
        assert pending_approval(g, "t1")["type"] == "approval"
        answer(g, {"decision": "approve"})
        assert [t.title for t in tasks.list_tasks()] == ["Renew road tax"]
        assert pending_approval(g, "t1") is None


# ---------- planning failures ----------


def test_question_skips_approval(settings):
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(question="Which task do you mean?")])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        turn = ask(make(settings, fake, mem, tasks), "move it")
        assert turn.answer == "Which task do you mean?"
        assert turn.approval is None


def test_invalid_plans_are_retried_then_give_up(settings):
    bad = PlannedAction(kind="complete", task_id=99)
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(bad), plan(bad)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        turn = ask(make(settings, fake, mem, tasks), "finish task 99")
        assert turn.nodes == [
            "supervisor",
            *["tasks/plan", "tasks/check", "tasks/plan", "tasks/check", "tasks/respond"],
            "tasks",
            "finish",
        ]
        assert "no open task #99" in turn.answer
        assert "no open task #99" in str(fake.calls[TaskPlan][1][-1])  # fed back to model


def test_second_attempt_can_succeed(settings):
    bad = PlannedAction(kind="create", title="Pay bill", due_text="1 Jan 2020")  # past
    good = PlannedAction(kind="create", title="Pay bill", due_text="1 Jan 2027")
    fake = FakeStructured(steps=[go("tasks")], plans=[plan(bad), plan(good)])
    with open_memory(settings) as mem, open_tasks(settings) as tasks:
        turn = ask(make(settings, fake, mem, tasks), "add pay bill")
        assert turn.approval["actions"] == ['Create task "Pay bill", due Fri 01 Jan 2027']


# ---------- idempotency ----------


def test_apply_is_idempotent(settings):
    with open_tasks(settings) as tasks:
        action = TaskAction(kind="create", title="Buy durian")
        first = tasks.apply(action, "plan-1:0")
        second = tasks.apply(action, "plan-1:0")
        assert second == first | {"replayed": True}
        assert len(tasks.list_tasks()) == 1
        tasks.apply(action, "plan-2:0")  # a new plan is a new operation
        assert len(tasks.list_tasks()) == 2


def test_tasks_are_per_user(settings):
    with open_tasks(settings) as mine:
        mine.apply(TaskAction(kind="create", title="Mine"), "k")
        other = TaskStore(mine.conn, "someone-else")
        assert other.list_tasks() == []
        assert other.apply(TaskAction(kind="delete", task_id=1), "k2")["ok"] is False


def test_reminders_due(settings):
    with open_tasks(settings) as tasks:
        tasks.apply(TaskAction(kind="create", title="A", remind_on=date(2026, 12, 17)), "1")
        tasks.apply(TaskAction(kind="create", title="B", remind_on=date(2026, 12, 25)), "2")
        assert [t.title for t in tasks.reminders_due(TODAY)] == ["A"]


# ---------- dates and validation (pure code) ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sunday", date(2026, 12, 20)),
        ("tomorrow", date(2026, 12, 18)),
        ("1 March 2027", date(2027, 3, 1)),
        ("2027-03-01", date(2027, 3, 1)),
        ("in 3 days", date(2026, 12, 20)),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text, TODAY) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a week before", date(2027, 2, 22)),
        ("2 days before", date(2027, 2, 27)),
        ("the day before", date(2027, 2, 28)),
        ("same day", date(2027, 3, 1)),
        ("on Friday", date(2026, 12, 18)),
    ],
)
def test_parse_reminder(text, expected):
    assert parse_reminder(text, date(2027, 3, 1), TODAY) == expected


def test_relative_reminder_needs_due_date():
    p = plan(PlannedAction(kind="create", title="X", remind_text="a week before"))
    actions, problems = to_actions(p, TODAY, "remind me a week before")
    assert actions == [] and "needs a due date" in problems[0]


def test_unrequested_reminder_is_dropped():
    p = plan(PlannedAction(kind="create", title="X", due_text="Saturday", remind_text="Friday"))
    [action], _ = to_actions(p, TODAY, "add X on Saturday")
    assert action.remind_on is None
    [action], _ = to_actions(p, TODAY, "add X on Saturday and remind me Friday")
    assert action.remind_on == date(2026, 12, 18)


def test_validate_catches_wrong_task_and_bad_dates():
    tasks = {1: Task(1, "Renew road tax", None, None, "open", "", None)}
    delete = TaskAction(kind="delete", task_id=1)
    assert "call" in validate([delete], tasks, TODAY, "Delete the call mum task")[0]
    assert validate([delete], tasks, TODAY, "delete the road tax task") == []
    assert validate([delete], tasks, TODAY, "tick it off") == []  # nothing named
    late = TaskAction(kind="create", title="X", due=date(2027, 1, 1), remind_on=date(2027, 1, 5))
    assert "after the due date" in validate([late], tasks, TODAY)[0]


def test_task_action_requires_ids():
    with pytest.raises(ValueError):
        TaskAction(kind="delete")
    with pytest.raises(ValueError):
        TaskAction(kind="create", title="  ")
