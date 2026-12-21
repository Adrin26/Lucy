"""The `apps` worker: an agent over connected MCP apps, with approval on every write.

Phase 5's task path is a fixed workflow: plan -> check -> approve -> execute. Apps can
have any number of tools and steps (find a slot, THEN book it), so here the model picks
the steps in a loop. The approval is still enforced by code: the middleware pauses the
graph after the model asks for a write tool and before the tool runs.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date, timedelta

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelRequest,
    SummarizationMiddleware,
    dynamic_prompt,
    hook_config,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from lucy.config import Settings
from lucy.dates import calendar_table, local_today
from lucy.mcp.client import App
from lucy.memory import long_term
from lucy.memory.tools import LucyContext
from lucy.prompts import load_prompt

# Starts the message the model gets when the user asks for a change (see run.py).
REVISE_PREFIX = "This was NOT done. The user wants a change first: "
WRONG_DATE = "Wrong date, nothing was done. "
MAX_DATE_CORRECTIONS = 2

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _iso_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _day_words(text: str, today: date) -> tuple[set[int], set[date]]:
    words = re.findall(r"[a-z]+", text.lower())
    weekdays = {_WEEKDAYS.index(w) for w in words if w in _WEEKDAYS}
    exact = {today} if "today" in words or "tonight" in words else set()
    if "tomorrow" in words:
        exact.add(today + timedelta(days=1))
    return weekdays, exact


def date_problem(args: dict, said: list[str], today: date) -> str | None:
    """Does a date in a tool call contradict the day words the user used?

    qwen2.5 turned "Thursday" into a Tuesday, and kept it even when the tool's answer
    said "Tue". `said` is newest first: "make it Wednesday" replaces an earlier
    "tomorrow". With no day word there is nothing to check, and approval is the guard."""
    for text in said:
        weekdays, exact = _day_words(text, today)
        if weekdays or exact:
            break
    else:
        return None
    for value in args.values():
        day = _iso_date(value)
        if day is None or day in exact or day.weekday() in weekdays:
            continue
        meant = exact | {today + timedelta(days=(w - today.weekday()) % 7 or 7) for w in weekdays}
        options = " or ".join(f"{d:%A} {d}" for d in sorted(meant))
        return f"{day} is a {day:%A}, but the user means {options}"
    return None


def _said(messages: list[BaseMessage]) -> tuple[list[str], int]:
    """The user's words this turn, newest first, and the date corrections so far."""
    said, corrections = [], 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            said.append(str(m.content))
            break
        if isinstance(m, ToolMessage):
            text = str(m.content)
            # The middleware puts its own sentence in front of our message.
            if text.startswith("User rejected the tool call") and REVISE_PREFIX in text:
                said.append(text.split(REVISE_PREFIX, 1)[1])
            corrections += text.startswith(WRONG_DATE)
    return said, corrections


class DateGuard(AgentMiddleware):
    """Send tool calls with a contradicting date back to the model, before they run and
    before the user is asked to approve them."""

    def __init__(self, today: Callable[[], date]):
        super().__init__()
        self.today = today

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime) -> dict | None:
        calls = getattr(state["messages"][-1], "tool_calls", None)
        if not calls:
            return None
        said, corrections = _said(state["messages"])
        if corrections >= MAX_DATE_CORRECTIONS:  # do not loop; the user still approves
            return None
        problems = [date_problem(c["args"], said, self.today()) for c in calls]
        found = next((p for p in problems if p), None)
        if found is None:
            return None
        text = f"{WRONG_DATE}{found}. Call the tool again with the right date."
        # Every call needs an answer, so none of this batch runs.
        return {
            "messages": [
                ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error")
                for c in calls
            ],
            "jump_to": "model",
        }


_OFFER = re.compile(
    r"\b(shall i|should i|do you want me to|would you like( me)? to|is (this|that) ok(ay)?)\b", re.I
)
_NUDGE = "Yes. Call the tool for it now. The system asks me to approve it before it runs."
# "Am I free?", "What is on Monday?": the user wants an answer, not a change.
_QUESTION = re.compile(
    r"^\W*(am|is|are|do|does|did|was|were|has|have|when|what|what's|which|who|where|how|why)\b",
    re.I,
)
# Any "has been ...ed / I've ...ed". Broad on purpose: a false alarm only adds a true
# sentence, while a missed claim misleads the user.
# "Book it if it's dry": the model may rightly decide not to book. Do not push it.
_CONDITION = re.compile(r"\b(if|unless|only when|provided|depending)\b", re.I)
_CLAIM = re.compile(
    r"\b(i've|i have|has been|have been|is now|are now|i)\s+(\w+\s+){0,2}?"
    r"(\w+ed|\w+tten|made|sent|put|set|done|moved)\b",
    re.I,
)
_NOT_RUN = ("User rejected the tool call", WRONG_DATE)


def _turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The user's last message and everything after it."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages


class Receipts(AgentMiddleware):
    """Add what really happened to the final reply, written by code.

    Asked "Is Friday at 3pm free?", qwen2.5 once replied "I've booked the meeting" with
    no tool call at all. Nothing was booked, but the user would have believed it."""

    def __init__(self, write_names: set[str]):
        super().__init__()
        self.write_names = write_names

    def wrap_model_call(self, request: ModelRequest, handler):
        response = handler(request)
        reply = response.result[-1]
        if getattr(reply, "tool_calls", None):
            return response
        results = [
            str(m.text)
            for m in _turn(request.messages)
            if isinstance(m, ToolMessage)
            and m.name in self.write_names
            and not str(m.text).startswith(_NOT_RUN)
        ]
        if results:
            note = "\n".join(f"[{r}]" for r in results)
        elif _CLAIM.search(str(reply.content)):
            note = "[Nothing was changed in your apps for this message.]"
        else:
            return response
        reply = reply.model_copy(update={"content": f"{reply.content}\n{note}"})
        return replace(response, result=[*response.result[:-1], reply])


class ActInsteadOfAsking(AgentMiddleware):
    """Turn "Shall I book it?" into the tool call, so the user is asked once, by the
    real approval. Prompt rules did not stop qwen2.5 from asking (6 of 15 runs worked).

    The second try is used only if it calls a write tool. It cannot change anything by
    itself, because every write still waits for approval."""

    def __init__(self, write_names: set[str]):
        super().__init__()
        self.write_names = write_names

    def wrap_model_call(self, request: ModelRequest, handler):
        response = handler(request)
        reply = response.result[-1]
        if getattr(reply, "tool_calls", None) or not _OFFER.search(str(reply.content)):
            return response
        turn = _turn(request.messages)
        asked = str(turn[0].content)
        if _QUESTION.match(asked) or _CONDITION.search(asked) or self._already_proposed(turn):
            return response  # a question, a condition, or the user has just said no
        # The extra messages are only in this request; they are not saved in the thread.
        messages = [*request.messages, reply, HumanMessage(_NUDGE)]
        second = handler(request.override(messages=messages))
        calls = getattr(second.result[-1], "tool_calls", None) or []
        return second if any(c["name"] in self.write_names for c in calls) else response

    def _already_proposed(self, turn: list[BaseMessage]) -> bool:
        calls = [c for m in turn for c in getattr(m, "tool_calls", [])]
        return any(c["name"] in self.write_names for c in calls)


class StopAfterNo(AgentMiddleware):
    """After the user says no, end the turn. qwen2.5 sometimes proposed the same booking
    again, or searched in a loop until the step limit, after a clear "no"."""

    @hook_config(can_jump_to=["end"])
    def after_model(self, state, runtime) -> dict | None:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return None
        refused = any(
            isinstance(m, ToolMessage)
            and str(m.content).startswith("User rejected the tool call")
            and REVISE_PREFIX not in str(m.content)
            for m in _turn(state["messages"])
        )
        if not refused:
            return None
        # Same id: this message REPLACES the model's tool calls in the state.
        stop = AIMessage("OK, I did not do it.", id=last.id)
        return {"messages": [stop], "jump_to": "end"}


def _readable(value) -> str:
    """Add the weekday to dates: people notice "Thu" more easily than "2026-12-24"."""
    day = _iso_date(value)
    return f"{day:%a} {value}" if day else str(value)


def describe_call(tool_call, state=None, runtime=None) -> str:
    """What the user sees before approving. It is built from the real arguments, not
    from what the model says it will do."""
    args = ", ".join(
        f"{k}: {_readable(v)}" for k, v in tool_call["args"].items() if v not in ("", None)
    )
    return f"{tool_call['name']} ({args})"


def build_apps_worker(
    model: BaseChatModel,
    apps: Sequence[App],
    settings: Settings,
    store=None,
    today: Callable[[], date] = local_today,
):
    reads = [t for app in apps for t in app.read]
    writes = [t for app in apps for t in app.write]
    if not reads and not writes:

        def not_connected(state) -> dict:
            return {"messages": [AIMessage("No app is connected for that. See `lucy apps`.")]}

        return RunnableLambda(not_connected)

    # The user's own descriptions from the config (so, trusted text).
    connected = "\n".join(f"- {a.name}: {a.description}" for a in apps if a.read or a.write)

    @dynamic_prompt
    def apps_prompt(request: ModelRequest) -> str:
        runtime = request.runtime
        facts = long_term.list_facts(runtime.store, runtime.context.user_id)
        return (
            f"{load_prompt('apps')}\n\nConnected apps:\n{connected}\n\n"
            f"Today is {today():%A, %Y-%m-%d}. Calendar table:\n{calendar_table(today())}\n\n"
            f"What you know about the user:\n{long_term.format_facts(facts)}"
        )

    return create_agent(
        model,
        tools=[*reads, *writes],
        middleware=[
            apps_prompt,
            SummarizationMiddleware(
                model,
                trigger=("tokens", settings.summarize_after_tokens),
                keep=("messages", settings.keep_recent_messages),
            ),
            # Built from the same list as the tools, so a write cannot be left out.
            HumanInTheLoopMiddleware(
                interrupt_on={
                    t.name: {
                        "allowed_decisions": ["approve", "reject"],
                        "description": describe_call,
                    }
                    for t in writes
                }
            ),
            # after_model hooks run last to first: these run before the approval.
            DateGuard(today),
            StopAfterNo(),
            Receipts({t.name for t in writes}),
            ActInsteadOfAsking({t.name for t in writes}),
        ],
        context_schema=LucyContext,
        store=store,
    )
