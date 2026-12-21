"""Router: one cheap structured call that picks the path for a message."""

from collections.abc import Sequence
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from lucy.prompts import load_prompt

ROUTES = ("general", "notes", "tasks", "apps")


class Route(BaseModel):
    route: Literal["general", "notes", "tasks", "apps"] = Field(
        description="the path for this message"
    )


def latest_question(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def router_input(messages: list[BaseMessage]) -> str:
    """The new message, plus Lucy's previous reply when there is one. Without it, an
    answer such as "10am is fine" cannot be routed."""
    question = latest_question(messages)
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content:
            source = f", from {m.name}" if m.name else ""  # the specialist (Phase 7)
            previous = str(m.content)[-300:]
            return f"Message: {question}\n\n(Lucy's previous reply{source}: {previous})"
    return f"Message: {question}"


def route_message(router_llm, messages: list[BaseMessage], apps: Sequence = ()) -> str:
    """Return a route. Falls back to 'general' if the model's answer is unusable:
    a wrong 'general' is harmless; a wrong 'tasks' would ask for a needless approval."""
    connected = "; ".join(f"{a.name} ({a.description})" for a in apps) or "none"
    system = load_prompt("router").replace("{apps}", connected)
    try:
        result = router_llm.invoke([("system", system), ("human", router_input(messages))])
    except (ValueError, TypeError):
        return "general"
    route = result.route if isinstance(result, Route) else getattr(result, "route", None)
    return route if route in ROUTES else "general"
