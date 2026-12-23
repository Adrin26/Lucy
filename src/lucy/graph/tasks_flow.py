"""The task workflow (Phase 5) as its own graph: a specialist that is a workflow, not an agent.

    START → plan → check ─┬─► approve ─┬─► execute → respond → END
              ▲   (retry) │  (pause)   ├─ revise ─► plan
              └───────────┘            └─ reject ─► respond

The model only proposes a TaskPlan; code validates, the user approves, code executes.
"""

import uuid
from collections.abc import Callable
from datetime import date

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, interrupt
from pydantic import ValidationError

from lucy.graph.apps import EARLIER_RESULTS
from lucy.graph.planner import TaskPlan, planner_messages, to_actions, validate
from lucy.graph.router import latest_question
from lucy.memory.tools import LucyContext
from lucy.safety import clean, not_yours
from lucy.tasks.store import TaskAction, TaskStore, describe

MAX_PLAN_ATTEMPTS = 2


class TaskFlowState(MessagesState):
    plan: list[dict]  # proposed TaskActions (JSON)
    plan_id: str  # makes execution idempotent (op key = plan_id:index)
    question: str | None  # planner asks the user instead of guessing
    feedback: str | None  # user's change request or validation errors
    attempts: int  # planning attempts this turn
    decision: str | None  # approve | reject | revise
    results: list[dict]  # what execute did


def build_tasks_flow(planner_llm, tasks: TaskStore, today: Callable[[], date]):
    def plan(state: TaskFlowState) -> dict:
        attempt = state.get("attempts", 0) + 1
        msgs = planner_messages(
            state["messages"], tasks.list_tasks(), today(), state.get("feedback")
        )
        try:
            result: TaskPlan = planner_llm.invoke(msgs)
        except (ValidationError, ValueError) as e:  # invalid or empty JSON
            return {"plan": [], "attempts": attempt, "feedback": f"Your plan was invalid: {e}"}
        said = " ".join([latest_question(state["messages"]), state.get("feedback") or ""])
        actions, problems = to_actions(result, today(), said)
        return {
            "plan": [a.model_dump(mode="json") for a in actions],
            # A usable plan wins over a question: small models add needless questions.
            "question": None if actions else ((result.question or "").strip() or None),
            "plan_id": uuid.uuid4().hex,  # new plan → new id → new operation keys
            "attempts": attempt,
            "feedback": "; ".join(problems) or None,
        }

    def check(state: TaskFlowState) -> dict:
        if state.get("feedback"):  # the plan could not even be read; skip validation
            return {}
        actions = [TaskAction(**a) for a in state.get("plan", [])]
        problems = validate(
            actions,
            {t.id: t for t in tasks.list_tasks()},
            today(),
            request=latest_question(state["messages"]),
        )
        if not actions and not state.get("question") and not state.get("feedback"):
            problems.append("the plan is empty; propose actions or ask a question")
        return {"feedback": "; ".join(problems) or state.get("feedback")}

    def after_check(state: TaskFlowState) -> str:
        if state.get("question"):
            return "respond"
        if state.get("feedback"):
            return "plan" if state["attempts"] < MAX_PLAN_ATTEMPTS else "respond"
        return "approve"

    def shown(state: TaskFlowState, runtime, current: dict) -> list[str]:
        """What the user approves, with a note where a title has words from another text."""
        asked, _, read = latest_question(state["messages"]).partition(EARLIER_RESULTS)
        read += "\n".join(str(m.content) for m in state["messages"] if isinstance(m, AIMessage))
        said = f"{getattr(runtime.context, 'said', '')}\n{asked}\n{state.get('feedback') or ''}"
        lines = []
        for a in (TaskAction(**a) for a in state["plan"]):
            note = not_yours(a.title, said, read) if a.title and a.kind == "create" else ""
            lines.append(" ".join(clean(describe(a, current) + note).split()))
        return lines

    def approve(state: TaskFlowState, runtime: Runtime[LucyContext]) -> dict:
        current = {t.id: t for t in tasks.list_tasks()}
        actions = [TaskAction(**a) for a in state["plan"]]
        # The graph PAUSES here. The checkpointer saves everything; the run can be
        # resumed later (even after a restart) with Command(resume={...}).
        answer = interrupt({"type": "approval", "actions": shown(state, runtime, current)})
        decision = answer.get("decision", "reject")
        if decision == "reject":
            for a in actions:
                tasks.audit.add(describe(a, current), "refused by the user")
        feedback = None
        if decision == "revise":
            # The planner must see its OWN earlier plan, or "make it Saturday"
            # gets applied to some other task.
            earlier = "; ".join(describe(a, current) for a in actions)
            feedback = (
                f"You proposed: {earlier}. The user did not approve it and wants this "
                f"change: {answer.get('feedback')}. Return the corrected plan in full."
            )
        return {
            "decision": decision,
            "feedback": feedback,
            "attempts": 0 if decision == "revise" else state["attempts"],
        }

    def after_approve(state: TaskFlowState) -> str:
        return {"approve": "execute", "revise": "plan"}.get(state["decision"], "respond")

    def execute(state: TaskFlowState) -> dict:
        results = []
        for i, a in enumerate(state["plan"]):
            # op key = plan id + position: a retried or replayed step never applies twice
            results.append(tasks.apply(TaskAction(**a), f"{state['plan_id']}:{i}"))
        return {"results": results}

    def respond(state: TaskFlowState) -> dict:
        # Written by code, not the model: it reports exactly what happened.
        if state.get("question"):
            text = state["question"]
        elif state.get("decision") == "reject":
            text = "OK, I didn't change anything."
        elif state.get("results"):
            lines = []
            for r in state["results"]:
                if r["ok"]:
                    verb = {
                        "create": "Added",
                        "complete": "Completed",
                        "delete": "Deleted",
                        "update": "Updated",
                    }[r["kind"]]
                    note = " (already done earlier; nothing changed)" if r.get("replayed") else ""
                    lines.append(f"- {verb} task #{r['task_id']}: {r['title']}{note}")
                else:
                    lines.append(f"- Could not {r['kind']}: {r['error']}")
            text = "Done:\n" + "\n".join(lines)
        else:
            text = (
                "Sorry, I couldn't turn that into a valid change to your tasks"
                f" ({state.get('feedback')}). Could you rephrase it?"
            )
        return {"messages": [AIMessage(text)]}

    retry = RetryPolicy(max_attempts=3)  # network hiccups to Ollama, SQLite locks
    g = StateGraph(TaskFlowState, context_schema=LucyContext)
    g.add_node("plan", plan, retry_policy=retry)
    g.add_node("check", check)
    g.add_node("approve", approve)
    g.add_node("execute", execute, retry_policy=retry)  # safe to retry: idempotent
    g.add_node("respond", respond)
    g.add_edge(START, "plan")
    g.add_edge("plan", "check")
    g.add_conditional_edges("check", after_check, ["plan", "approve", "respond"])
    g.add_conditional_edges("approve", after_approve, ["execute", "plan", "respond"])
    g.add_edge("execute", "respond")
    g.add_edge("respond", END)
    # No checkpointer of its own: inside Lucy it uses hers, so its pauses are saved too.
    return g.compile(name="tasks")
