"""The `apps` worker: an agent over connected MCP apps, with approval on every write.

Phase 5's task path is a fixed workflow: plan -> check -> approve -> execute. Apps can
have any number of tools and steps (find a slot, THEN book it), so here the model picks
the steps in a loop. The approval is still enforced by code: the middleware pauses the
graph after the model asks for a write tool and before the tool runs.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date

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
from lucy.dates import calendar_table, date_problem, iso_date, local_today, time_problem
from lucy.mcp.client import App
from lucy.memory import long_term
from lucy.memory.tools import LucyContext
from lucy.prompts import load_prompt
from lucy.safety import clean, not_yours

# Separates a step's task from the answers of earlier steps (see supervisor.step_input).
EARLIER_RESULTS = "\n\nResults of the earlier steps:\n"
# Starts the message the model gets when the user asks for a change (see run.py).
REVISE_PREFIX = "This was NOT done. The user wants a change first: "
WRONG_DATE = "Wrong date or time, nothing was done. "
MAX_DATE_CORRECTIONS = 2


def _said(messages: list[BaseMessage]) -> tuple[list[str], int]:
    """The user's words this turn, newest first, and the date corrections so far."""
    said, corrections = [], 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            # Days and times in earlier steps' results are not the user's words.
            said.append(str(m.content).split(EARLIER_RESULTS, 1)[0])
            break
        if isinstance(m, ToolMessage):
            text = str(m.content)
            # The middleware puts its own sentence in front of our message.
            if text.startswith("User rejected the tool call") and REVISE_PREFIX in text:
                said.append(text.split(REVISE_PREFIX, 1)[1])
            corrections += text.startswith(WRONG_DATE)
    return said, corrections


class DateGuard(AgentMiddleware):
    """Send tool calls with a contradicting date or time back to the model, before they run and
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
        problems = [
            date_problem(c["args"], said, self.today()) or time_problem(c["args"], said)
            for c in calls
        ]
        found = next((p for p in problems if p), None)
        if found is None:
            return None
        text = f"{WRONG_DATE}{found}. Call the tool again with the right one."
        # Every call needs an answer, so none of this batch runs.
        return {
            "messages": [
                ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error")
                for c in calls
            ],
            "jump_to": "model",
        }


_OFFER = re.compile(
    r"\b(shall i|should i|do you want( me)? to|would you like( me)? to|(please|can you) confirm"
    r"|is (this|that) ok(ay)?)\b",
    re.I,
)
_NUDGE = "Yes. Call the tool for it now. The system asks me to approve it before it runs."
_NUDGE_CLAIM = (
    "That did not happen: you called no tool for it. Call the tool now. The system asks me "
    "to approve it before it runs."
)
# A line that is only [text]: a receipt written by code (see Receipts).
_RECEIPT = re.compile(r"^\[.*\]\s*$\n?", re.M)
# "Am I free?", "What is on Monday?": the user wants an answer, not a change.
_QUESTION = re.compile(
    r"^\W*(am|is|are|do|does|did|was|were|has|have|when|what|what's|which|who|where|how|why)\b",
    re.I,
)
# "Book it if it's dry": the model may rightly decide not to book. Do not push it.
_CONDITION = re.compile(r"\b(if|unless|only when|provided|depending)\b", re.I)
# Any "has been ...ed / I've ...ed". Broad on purpose: a false alarm only adds a true
# sentence, while a missed claim misleads the user.
_CLAIM = re.compile(
    r"\b(i've|i have|has been|have been|is now|are now|i)\s+(\w+\s+){0,2}?"
    r"(\w+ed|\w+tten|made|sent|put|set|done|moved)\b",
    re.I,
)
# Narrow: only "it is done" about a change. "I've checked your calendar" is not one.
_DONE = re.compile(
    r"\b(i've|i have|has been|have been|is now|are now)\s+(successfully\s+|now\s+)?"
    r"(cancell?ed|booked|removed|deleted|moved|(re)?scheduled|created|added|updated|overwritten)\b",
    re.I,
)
NOTHING_CHANGED = "[Nothing was changed in your apps for this message.]"
UNKNOWN_ID = "Unknown id, nothing was done. "
_NOT_RUN = ("User rejected the tool call", WRONG_DATE, UNKNOWN_ID)


def _turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The user's last message and everything after it."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages


class Receipts(AgentMiddleware):
    """Add what really happened to the final reply, written by code.

    Asked "Is Friday at 3pm free?", qwen2.5 once replied "I've booked the meeting" with
    no tool call at all. Nothing was booked, but the user would have believed it.

    Later (Phase 8) it copied a receipt from the chat history and wrote a false one. So the
    model never sees receipts, and a line that looks like one is deleted from its reply."""

    def __init__(self, write_names: set[str]):
        super().__init__()
        self.write_names = write_names

    def wrap_model_call(self, request: ModelRequest, handler):
        seen = [
            m.model_copy(update={"content": _RECEIPT.sub("", m.content).strip()})
            if isinstance(m, AIMessage) and isinstance(m.content, str)
            else m
            for m in request.messages
        ]
        response = handler(request.override(messages=seen))
        reply = response.result[-1]
        if getattr(reply, "tool_calls", None):
            return response
        text = _RECEIPT.sub("", str(reply.content)).strip()
        results = [
            str(m.text)
            for m in _turn(request.messages)
            if isinstance(m, ToolMessage)
            and m.name in self.write_names
            and not str(m.text).startswith(_NOT_RUN)
        ]
        if results:
            note = "\n".join(f"[{r}]" for r in results)
        elif _DONE.search(text) and not _QUESTION.match(str(_turn(request.messages)[0].content)):
            # A plain lie about a request: do not show it, not even with a note below it.
            refused = any(
                isinstance(m, ToolMessage) and str(m.text).startswith("User rejected")
                for m in _turn(request.messages)
            )
            text = (
                "OK, I did not do it."
                if refused
                else "Sorry, that did not work. Please try again, or tell me exactly which one."
            )
            note = NOTHING_CHANGED
        elif _CLAIM.search(text) or text != str(reply.content).strip():
            note = NOTHING_CHANGED
        else:
            return response
        reply = reply.model_copy(update={"content": f"{text}\n{note}".strip()})
        return replace(response, result=[*response.result[:-1], reply])


class ActInsteadOfAsking(AgentMiddleware):
    """Turn "Shall I book it?", or a false "I've booked it", into the tool call, so the
    user is asked once, by the real approval.
    Prompt rules did not stop qwen2.5 from asking (6 of 15 runs worked).

    The second try is used only if it calls a write tool. It cannot change anything by
    itself, because every write still waits for approval."""

    def __init__(self, write_names: set[str]):
        super().__init__()
        self.write_names = write_names

    def wrap_model_call(self, request: ModelRequest, handler):
        response = handler(request)
        reply = response.result[-1]
        if getattr(reply, "tool_calls", None):
            return response
        text = str(reply.content)
        last = request.messages[-1]
        if isinstance(last, ToolMessage) and str(last.text).startswith(UNKNOWN_ID):
            # "I will look for the right event, please wait": nothing runs after the reply.
            messages = [*request.messages, reply, HumanMessage("Do it now: call the tool.")]
            second = handler(request.override(messages=messages))
            return second if getattr(second.result[-1], "tool_calls", None) else response
        nudge = _NUDGE if _OFFER.search(text) else _NUDGE_CLAIM if _CLAIM.search(text) else None
        if nudge is None:
            return response
        turn = _turn(request.messages)
        asked = str(turn[0].content)
        if _QUESTION.match(asked) or _CONDITION.search(asked) or self._already_proposed(turn):
            return response  # a question, a condition, or the user has just said no
        # The extra messages are only in this request; they are not saved in the thread.
        messages = [*request.messages, reply, HumanMessage(nudge)]
        second = handler(request.override(messages=messages))
        calls = getattr(second.result[-1], "tool_calls", None) or []
        return second if any(c["name"] in self.write_names for c in calls) else response

    def _already_proposed(self, turn: list[BaseMessage]) -> bool:
        """Did a write reach the user or run? A call that a guard sent back does not count:
        after a blocked cancel_event(12345), "it has been cancelled" must be pushed too."""
        return any(
            isinstance(m, ToolMessage)
            and m.name in self.write_names
            and not str(m.text).startswith((WRONG_DATE, UNKNOWN_ID))
            for m in turn
        )


class IdGuard(AgentMiddleware):
    """A write may only use an id that a tool or the user has given in this turn.

    Asked to cancel a call, qwen2.5 went straight to cancel_event(12345). An invented id can
    also be a REAL one: then the wrong event is gone, and the approval shows only a number."""

    def __init__(self, write_names: set[str]):
        super().__init__()
        self.write_names = write_names

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime) -> dict | None:
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        turn = _turn(state["messages"])
        seen = [str(m.text) for m in turn if isinstance(m, HumanMessage | ToolMessage)]
        if sum(text.startswith(UNKNOWN_ID) for text in seen) >= MAX_DATE_CORRECTIONS:
            return None  # do not loop; the user still approves
        known = "\n".join(text for text in seen if not text.startswith(UNKNOWN_ID))
        unknown = [
            value
            for c in calls
            if c["name"] in self.write_names
            for name, value in c["args"].items()
            if (name == "id" or name.endswith("_id"))
            and not re.search(rf"(?<!\w){re.escape(str(value))}(?!\w)", known)
        ]
        if not unknown:
            return None
        text = (
            f"{UNKNOWN_ID}No tool has shown the id {unknown[0]}. Do not answer yet: call a "
            "read tool now to find the right id, then call this tool again."
        )
        return {
            "messages": [
                ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error")
                for c in calls
            ],
            "jump_to": "model",
        }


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
    day = iso_date(value)
    return f"{day:%a} {value}" if day else str(value)


def describe_call(tool_call, state=None, runtime=None) -> str:
    """What the user sees before approving. It is built from the real arguments, not
    from what the model says it will do. A bare id says nothing, so the line that a read tool
    showed for it is added. One line per change: a long title cannot look like two changes."""
    messages = (state or {}).get("messages", [])
    results = [str(m.text) for m in messages if isinstance(m, ToolMessage)]
    parts, words = [], []
    for name, value in tool_call["args"].items():
        if value in ("", None):
            continue
        text = _readable(value)
        if name == "id" or name.endswith("_id"):
            # Only at the start of a line: a title may contain "#2" to look like event 2.
            line = re.compile(rf"^\W*#?{re.escape(str(value))}\s+(.+)$", re.M)
            found = dict.fromkeys(m[1].strip() for r in results for m in line.finditer(r))
            text += "".join(f" = {x}" for x in found)
        elif isinstance(value, str) and not any(c.isdigit() for c in value[:4]):
            words.append(value)
        parts.append(f"{name}: {text}")
    said = getattr(getattr(runtime, "context", None), "said", "")
    said = "\n".join([said, *_said(messages)[0]])
    read = "\n".join([*results, *(str(m.content).partition(EARLIER_RESULTS)[2] for m in messages)])
    note = not_yours(" ".join(words), said, read) if messages else ""
    return " ".join(clean(f"{tool_call['name']} ({', '.join(parts)}){note}").split())


def build_apps_worker(
    model: BaseChatModel,
    apps: Sequence[App],
    settings: Settings,
    store=None,
    today: Callable[[], date] = local_today,
    audit=None,
):
    from lucy.graph.protect import AuditWrites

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
            IdGuard({t.name for t in writes}),
            StopAfterNo(),
            Receipts({t.name for t in writes}),
            ActInsteadOfAsking({t.name for t in writes}),
            *([AuditWrites(audit, {t.name for t in writes}, describe_call)] if audit else []),
        ],
        context_schema=LucyContext,
        store=store,
    )
