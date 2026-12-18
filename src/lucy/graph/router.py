"""Router: one cheap structured call that picks the path for a message."""

from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from lucy.prompts import load_prompt

ROUTES = ("general", "notes", "action")


class Route(BaseModel):
    route: Literal["general", "notes", "action"] = Field(description="the path for this message")


def latest_question(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def route_message(router_llm, messages: list[BaseMessage]) -> str:
    """Return a route. Falls back to 'general' if the model's answer is unusable:
    a wrong 'general' is harmless; a wrong 'action' would ask for a needless approval."""
    try:
        result = router_llm.invoke(
            [("system", load_prompt("router")), ("human", latest_question(messages))]
        )
    except (ValueError, TypeError):
        return "general"
    route = result.route if isinstance(result, Route) else getattr(result, "route", None)
    return route if route in ROUTES else "general"
