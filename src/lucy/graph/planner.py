"""Planner: turns an action request into proposed TaskActions (not executed yet).

Lessons built in (from live runs with qwen2.5:7b):
- The model writes a short `thinking` line first: without it, JSON-only output
  sometimes degenerated into an empty object `{ }`.
- The model COPIES date words ("Sunday", "a week before"); code turns them into
  dates. Asked to calculate, it put "Sunday" on 7 January.
- `actions` is required, so an empty answer is an error (and a retry), not a silent
  "nothing to do".
"""

import re
from datetime import date, timedelta
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from lucy.dates import calendar_table, date_problem, meant_dates, parse_date
from lucy.prompts import load_prompt
from lucy.tasks.store import Task, TaskAction, format_tasks


class PlannedAction(BaseModel):
    kind: Literal["create", "complete", "delete", "update"] = Field(
        description="create a new task, or complete / delete / update an existing one"
    )
    task_id: int | None = Field(
        default=None, description="id of an EXISTING task from the list. null for create."
    )
    title: str | None = Field(default=None, description="short task title starting with a verb")
    due_text: str | None = Field(
        default=None,
        description='the due date in the user\'s own words, e.g. "Sunday", "1 March 2027", '
        '"tomorrow". null if they gave none.',
    )
    remind_text: str | None = Field(
        default=None,
        description='when to remind, in the user\'s own words, e.g. "a week before", '
        '"2 days before", "on Friday". null if they did not ask for a reminder.',
    )


class TaskPlan(BaseModel):
    thinking: str = Field(description="one short sentence: what the user wants changed")
    actions: list[PlannedAction] = Field(description="the changes to make; [] only if asking")
    question: str | None = Field(
        default=None, description="ask this instead of guessing if the request is unclear"
    )


def conversation(history: list[BaseMessage], last: int = 4) -> list[BaseMessage]:
    """Only plain user/assistant turns, and only the last few: tool messages from
    other paths and long histories made the planner's output degenerate."""
    turns = [
        m
        for m in history
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and m.content and not m.tool_calls)
    ]
    return turns[-last:]


def planner_messages(
    history: list[BaseMessage], tasks: list[Task], today: date, feedback: str | None
) -> list:
    context = (
        f"{load_prompt('planner')}\n\n"
        f"Today is {today:%A, %Y-%m-%d}.\n{calendar_table(today)}\n\n"
        f"Current open tasks:\n{format_tasks(tasks)}"
    )
    msgs = [("system", context), *conversation(history)]
    if feedback:
        msgs.append(("human", feedback))
    return msgs


# ---------- dates: words -> date, in code ----------

_NUMBERS = {"a": 1, "an": 1, "one": 1, "the": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_BEFORE = re.compile(r"(?:(\d+|a|an|one|two|three|four|five|the)\s+)?(day|week)s?\s+before", re.I)


def parse_reminder(text: str, due: date | None, today: date) -> date | None:
    m = _BEFORE.search(text)
    if m:
        if due is None:
            raise ValueError(f'"{text}" needs a due date')
        n = m.group(1) or "1"
        count = int(n) if n.isdigit() else _NUMBERS[n.lower()]
        return due - timedelta(days=count * (7 if m.group(2).lower() == "week" else 1))
    if re.search(r"\b(same day|on the day)\b", text, re.I):
        return due
    return parse_date(re.sub(r"^\s*on\s+", "", text, flags=re.I), today)


def _only_date(request: str, today: date) -> date:
    """The date the user's day word means. Code corrects it, because asking the model again
    made it worse: it then changed another task. The user still approves the result."""
    meant = meant_dates(request, today)
    if len(meant) != 1:
        raise ValueError("copy the user's own words for the date")
    return meant[0]


def to_actions(
    plan: TaskPlan, today: date, request: str = ""
) -> tuple[list[TaskAction], list[str]]:
    """Turn the model's plan into validated TaskActions. Returns (actions, problems).

    `request` is what the user said this turn (plus any feedback). A reminder the user
    never asked for is dropped: the model likes to add one "to be helpful"."""
    wants_reminder = "remind" in request.lower()
    actions, problems = [], []
    for n, p in enumerate(plan.actions, 1):
        if not wants_reminder:
            p = p.model_copy(update={"remind_text": None})
        try:
            due = parse_date(p.due_text, today) if p.due_text else None
            if p.due_text and due is None:
                raise ValueError(f'could not understand the date "{p.due_text}"')
            # The model is told to copy the user's words. When it writes a date instead, it
            # calculated it: "Thursday" became a Tuesday. Check it against the words.
            if p.due_text and date_problem({"date": p.due_text}, [request], today):
                due = _only_date(request, today)
            remind = parse_reminder(p.remind_text, due, today) if p.remind_text else None
            if p.remind_text and remind is None:
                raise ValueError(f'could not understand the reminder "{p.remind_text}"')
            if p.remind_text and date_problem({"date": p.remind_text}, [request], today):
                remind = _only_date(request, today)
            actions.append(
                TaskAction(kind=p.kind, task_id=p.task_id, title=p.title, due=due, remind_on=remind)
            )
        except ValueError as e:
            problems.append(f"action {n}: {e}")
    return actions, problems


def _named_phrases(request: str) -> list[str]:
    """Words in "the X task" / "task X" style phrases: what the user calls the task."""
    m = re.search(r"\bthe (.+?) task\b|\btask (?:to )?(.+)$", request.lower())
    return [g for g in (m.groups() if m else ()) if g]


_WORD = re.compile(r"[a-z0-9]+")
_COMMON = {"a", "an", "the", "to", "my", "of", "for", "and", "task", "on", "in", "it"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _COMMON}


def validate(
    plan: list[TaskAction], tasks: dict[int, Task], today: date, request: str | None = None
) -> list[str]:
    """Checks the model cannot be trusted to do. Returns problems, [] if fine.

    `request` (the user's words): if it names a task ("delete the call mum task") but
    the chosen task shares no word with it, the model probably picked the wrong one.
    A request that names nothing ("tick it off") is not checked; approval covers it."""
    problems = []
    asked = _words(request or "")
    for n, a in enumerate(plan, 1):
        if a.kind != "create" and a.task_id not in tasks:
            problems.append(f"action {n}: there is no open task #{a.task_id}")
        elif a.kind in ("complete", "delete") and request:
            others = set().union(*(_words(t.title) for t in tasks.values()))
            named = asked & (others | _words(" ".join(_named_phrases(request))))
            if named and not (named & _words(tasks[a.task_id].title)):
                problems.append(
                    f"action {n}: the user named {sorted(named)}, but task #{a.task_id} is "
                    f'"{tasks[a.task_id].title}". If no open task matches, return no '
                    "actions and say so in `question`"
                )
        if a.due and a.due < today:
            problems.append(f"action {n}: due date {a.due} is in the past")
        if a.remind_on and a.remind_on < today:
            problems.append(f"action {n}: reminder date {a.remind_on} is in the past")
        if a.due and a.remind_on and a.remind_on > a.due:
            problems.append(f"action {n}: reminder {a.remind_on} is after the due date {a.due}")
    return problems
