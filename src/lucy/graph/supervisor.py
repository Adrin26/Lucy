"""Phase 7 supervisor: one structured call that turns a message into ordered steps.

"Plan, then execute": the supervisor plans all steps at once, then code runs them one by
one and gives each step the earlier answers. A small model does this more reliably than
a supervisor that is itself a tool-calling agent deciding after every step.
"""

import re
from collections.abc import Sequence
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from lucy.graph.apps import EARLIER_RESULTS
from lucy.graph.router import router_input
from lucy.graph.specialists import NAMES, SPECIALISTS
from lucy.prompts import load_prompt
from lucy.safety import redact

MAX_STEPS = 4


class Step(BaseModel):
    agent: Literal["chat", "research", "notes", "tasks", "apps"] = Field(
        description="which specialist does this step"
    )
    task: str = Field(description="complete instruction for that specialist alone")
    condition: str | None = Field(
        default=None,
        description="only for 'if' or 'unless' requests: what must be true for this step "
        "to run, e.g. 'it will be dry on Sunday'. null otherwise.",
    )


class Check(BaseModel):
    reason: str = Field(description="one sentence: what the earlier results say")
    met: bool = Field(description="true only if the results clearly show the condition is true")


_CONDITION = re.compile(r"\b(if|unless|only when|provided)\b", re.I)


def condition_of(step: Step, number: int) -> str | None:
    """The supervisor rarely fills `condition`: it writes "book ... if it is dry" in the
    task. So code also treats a later step with if/unless in its task as conditional."""
    if step.condition:
        return step.condition
    if number > 0 and _CONDITION.search(step.task):
        return step.task
    return None


def check_condition(check_llm, condition: str, done: list[dict]) -> Check:
    """One small yes/no question, asked by code before a conditional step runs.

    qwen2.5 booked "a jog if it's dry" right after reading "99% rain" (2 of 3 runs):
    keeping a condition in mind while using tools was too much. A separate question,
    with nothing else to do, is easy. When in doubt the step is skipped."""
    results = "\n".join(f"- {d['agent']}: {d['answer']}" for d in done) or "(none)"
    try:
        return check_llm.invoke(
            [
                (
                    "system",
                    "Decide if a condition is true, using only the results given. The "
                    "condition may be part of an instruction: judge only the condition "
                    "(the if/unless part), not the action. If the results do not clearly "
                    "say, it is not met.",
                ),
                ("human", f"Condition: {condition}\n\nResults:\n{results}"),
            ]
        )
    except (ValueError, TypeError):
        return Check(reason="the condition could not be checked", met=False)


class Plan(BaseModel):
    steps: list[Step] = Field(description="usually one step; several only for mixed requests")


def supervisor_prompt(apps: Sequence = ()) -> str:
    lines = [f"- {s.name}: {s.job}" for s in SPECIALISTS]
    if connected := ", ".join(f"{a.name} ({a.description})" for a in apps):
        lines[-1] += f". Connected apps: {connected}"
    return load_prompt("supervisor").replace("{specialists}", "\n".join(lines))


def merge(steps: list[Step]) -> list[Step]:
    """Join neighbouring steps for the same specialist: it can do both in one go, and
    one step means one approval instead of two."""
    merged: list[Step] = []
    for step in steps:
        last = merged[-1] if merged else None
        if last and last.agent == step.agent and not (last.condition or step.condition):
            merged[-1] = Step(agent=step.agent, task=f"{merged[-1].task} Also: {step.task}")
        else:
            merged.append(step)
    return merged[:MAX_STEPS]


def plan_steps(supervisor_llm, messages: list[BaseMessage], apps: Sequence = ()) -> list[Step]:
    """Never fails: an unusable answer becomes one chat step, which only talks."""
    text = str(messages[-1].content) if messages else ""
    try:
        plan = supervisor_llm.invoke(
            [("system", supervisor_prompt(apps)), ("human", router_input(messages))]
        )
        steps = merge([s for s in plan.steps if s.agent in NAMES])
    except (ValueError, TypeError, AttributeError):
        steps = []
    return steps or [Step(agent="chat", task=text)]


def supervisor_eval(settings):
    """For `python -m lucy.evals routing`: the specialist sequence for a conversation."""
    from lucy.llm.models import get_chat_model
    from lucy.mcp.client import App

    llm = get_chat_model(settings.model_copy(update={"temperature": 0}))
    supervisor_llm = llm.with_structured_output(Plan)
    apps = [App("calendar", "the user's calendar: events, meetings, appointments, free time")]

    def route(messages: list[BaseMessage]) -> list[str]:
        return [s.agent for s in plan_steps(supervisor_llm, messages, apps)]

    return route


def step_input(
    step: Step, number: int, total: int, conversation: list[BaseMessage], done: list[dict]
) -> list[BaseMessage]:
    """What one specialist sees: context isolation.

    A single step gets the recent conversation word for word, so follow-ups work. In a
    multi-step plan each specialist gets only its own task and the earlier answers, so
    it cannot try to do the other steps too."""
    if total == 1:
        return conversation
    earlier = "\n".join(f"- {d['agent']}: {d['answer']}" for d in done)
    if step.agent == "research":  # the only specialist that sends text to the internet
        earlier = redact(earlier)
    text = step.task + (f"{EARLIER_RESULTS}{earlier}" if earlier else "")
    return [HumanMessage(text)]


def combine(done: list[dict]) -> AIMessage:
    """The final reply, joined by code: no extra model call that could change facts."""
    # `name` records which specialist answered last; the supervisor reads it to route
    # a short follow-up ("11am please") back to the same specialist.
    text = "\n\n".join(d["answer"] for d in done if d["answer"])
    return AIMessage(text, name=done[-1]["agent"] if done else None)
