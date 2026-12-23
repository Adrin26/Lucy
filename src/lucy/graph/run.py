"""Run one turn of the graph, handle pauses (approvals), inspect history."""

import time
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from lucy.graph.apps import REVISE_PREFIX
from lucy.memory.tools import LucyContext


@dataclass
class Turn:
    answer: str | None  # final text, or None while waiting for approval
    approval: dict | None = None  # interrupt payload, if the graph paused
    nodes: list[str] = field(default_factory=list)  # path taken, e.g. router → plan → ...
    seconds: float = 0.0
    tools: list[str] = field(default_factory=list)  # tools called this turn


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}


def _pending(graph, thread_id: str) -> dict | None:
    state = graph.get_state(_config(thread_id))
    return state.interrupts[0].value if state.interrupts else None


def pending_approval(graph, thread_id: str) -> dict | None:
    """The waiting approval, in one shape for both sources: the task workflow's own
    interrupt, and the approval middleware of the apps agent."""
    value = _pending(graph, thread_id)
    if value and "action_requests" in value:
        return {
            "type": "approval",
            "actions": [request["description"] for request in value["action_requests"]],
        }
    return value


def _app_decisions(decision: dict, count: int) -> dict:
    """Translate one answer into the middleware's format: one decision per tool call."""
    if decision["decision"] == "approve":
        one = {"type": "approve"}
    elif decision["decision"] == "revise":
        one = {
            "type": "reject",
            "message": f"{REVISE_PREFIX}{decision.get('feedback')}. "
            "Call the tool again with the correction.",
        }
    else:
        one = {
            "type": "reject",
            "message": "The user said no. This was NOT done. Do not try it again.",
        }
    return {"decisions": [one] * count}


def _stream(graph, payload, config: dict, thread_id: str, user_id: str, on_node) -> Turn:
    start = time.perf_counter()
    nodes: list[str] = []
    try:
        for namespace, update in graph.stream(
            payload,
            config,
            context=LucyContext(user_id=user_id),
            stream_mode="updates",
            subgraphs=True,  # also report steps inside specialists, e.g. tasks/plan
        ):
            prefix = "/".join(part.split(":")[0] for part in namespace)
            for node in update:
                if node == "__interrupt__" or "." in node:
                    continue  # middleware steps are noise in the path
                name = f"{prefix}/{node}" if prefix else node
                nodes.append(name)
                if on_node:
                    on_node(name)
    except GraphRecursionError:
        text = "Sorry, I stopped: that took too many steps. Check what was done so far."
        return Turn(text, None, nodes, time.perf_counter() - start)

    approval = pending_approval(graph, thread_id)
    answer, tools = None, []
    if approval is None:
        values = graph.get_state(_config(thread_id)).values
        last = values["messages"][-1]
        answer = last.content if isinstance(last, AIMessage) else ""
        tools = [name for step in values.get("done", []) for name in step["tools"]]
    return Turn(answer, approval, nodes, time.perf_counter() - start, tools)


def send(
    graph, text: str, *, thread_id: str, user_id: str, on_node=None, only: str | None = None
) -> Turn:
    """`only`: skip the supervisor and run this one specialist."""
    payload = {"messages": [HumanMessage(text)], "only": only}
    return _stream(graph, payload, _config(thread_id), thread_id, user_id, on_node)


def resume(graph, decision: dict, *, thread_id: str, user_id: str, on_node=None) -> Turn:
    """decision: {"decision": "approve"} | {"decision": "reject"} |
    {"decision": "revise", "feedback": "make it the 15th instead"}"""
    value = _pending(graph, thread_id)
    if value and "action_requests" in value:
        decision = _app_decisions(decision, len(value["action_requests"]))
    payload = Command(resume=decision)
    return _stream(graph, payload, _config(thread_id), thread_id, user_id, on_node)


def unfinished(graph, thread_id: str) -> str | None:
    """The user's message, if a run stopped in the middle (an outage, a restart, a timeout)."""
    state = graph.get_state(_config(thread_id))
    if not state.next or state.interrupts:
        return None
    asked = [m for m in state.values.get("messages", []) if isinstance(m, HumanMessage)]
    return str(asked[-1].content) if asked else None


def carry_on(graph, *, thread_id: str, user_id: str, on_node=None) -> Turn:
    """Continue an unfinished run from its last saved step. Finished steps do not run again."""
    return _stream(graph, None, _config(thread_id), thread_id, user_id, on_node)


def history(graph, thread_id: str, limit: int = 30) -> list[dict]:
    """Checkpoints of a thread, newest first: id, step, message count, what runs next."""
    rows = []
    for snap in graph.get_state_history(_config(thread_id), limit=limit):
        rows.append(
            {
                "checkpoint_id": snap.config["configurable"]["checkpoint_id"],
                "step": (snap.metadata or {}).get("step"),
                "source": (snap.metadata or {}).get("source"),
                "next": ", ".join(snap.next),
                "messages": len(snap.values.get("messages", [])),
            }
        )
    return rows


def replay(graph, thread_id: str, checkpoint_id: str, user_id: str, on_node=None) -> Turn:
    """Time travel: run again from an earlier checkpoint. This creates a new branch of
    the thread; the old branch is kept in the history."""
    config = {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}}
    return _stream(graph, None, config, thread_id, user_id, on_node)
