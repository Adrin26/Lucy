"""Run one turn of the graph, handle pauses (approvals), inspect history."""

import time
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from lucy.memory.tools import LucyContext


@dataclass
class Turn:
    answer: str | None  # final text, or None while waiting for approval
    approval: dict | None = None  # interrupt payload, if the graph paused
    nodes: list[str] = field(default_factory=list)  # path taken, e.g. router → plan → ...
    seconds: float = 0.0


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}


def pending_approval(graph, thread_id: str) -> dict | None:
    state = graph.get_state(_config(thread_id))
    return state.interrupts[0].value if state.interrupts else None


def _run(graph, payload, thread_id: str, user_id: str, on_node=None) -> Turn:
    start = time.perf_counter()
    nodes: list[str] = []
    for update in graph.stream(
        payload, _config(thread_id), context=LucyContext(user_id=user_id), stream_mode="updates"
    ):
        for node in update:
            if node != "__interrupt__":
                nodes.append(node)
                if on_node:
                    on_node(node)

    approval = pending_approval(graph, thread_id)
    answer = None
    if approval is None:
        last = graph.get_state(_config(thread_id)).values["messages"][-1]
        answer = last.content if isinstance(last, AIMessage) else ""
    return Turn(answer, approval, nodes, time.perf_counter() - start)


def send(graph, text: str, *, thread_id: str, user_id: str, on_node=None) -> Turn:
    return _run(graph, {"messages": [HumanMessage(text)]}, thread_id, user_id, on_node)


def resume(graph, decision: dict, *, thread_id: str, user_id: str, on_node=None) -> Turn:
    """decision: {"decision": "approve"} | {"decision": "reject"} |
    {"decision": "revise", "feedback": "make it the 15th instead"}"""
    return _run(graph, Command(resume=decision), thread_id, user_id, on_node)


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
    start = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}}
    nodes = []
    for update in graph.stream(
        None, config, context=LucyContext(user_id=user_id), stream_mode="updates"
    ):
        for node in update:
            if node != "__interrupt__":
                nodes.append(node)
                if on_node:
                    on_node(node)
    approval = pending_approval(graph, thread_id)
    answer = None
    if approval is None:
        last = graph.get_state(_config(thread_id)).values["messages"][-1]
        answer = last.content
    return Turn(answer, approval, nodes, time.perf_counter() - start)
