"""Phase 5: Lucy as a LangGraph workflow.

    START → router ─┬─► general ───────────────────────────────────► END
                    ├─► notes ─────────────────────────────────────► END
                    └─► plan → validate ─┬─► approve ─┬─► execute → respond → END
                          ▲              │            ├─► (revise) ─┐
                          └──(retry)─────┘            └─► (reject) ─┴► respond

- general / notes are `create_agent` loops used as subgraph nodes.
- The action path is a fixed workflow: the model only proposes; code validates;
  the user approves (interrupt); code executes.
"""

import uuid
from collections.abc import Callable, Sequence
from datetime import date, datetime
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt
from pydantic import ValidationError

from lucy.agents.assistant import make_prompt_middleware
from lucy.config import Settings, get_settings
from lucy.graph.planner import TaskPlan, planner_messages, to_actions, validate
from lucy.graph.router import Route, latest_question, route_message
from lucy.graph.state import LucyState
from lucy.knowledge.index import KnowledgeBase
from lucy.memory.storage import Memory
from lucy.memory.tools import MEMORY_TOOLS, LucyContext
from lucy.tasks.store import TaskAction, TaskStore, describe
from lucy.tasks.tools import make_task_tools
from lucy.tools.clock import DEFAULT_TZ

MAX_PLAN_ATTEMPTS = 2


def _today() -> date:
    return datetime.now(ZoneInfo(DEFAULT_TZ)).date()


def build_graph(
    model: BaseChatModel,
    *,
    memory: Memory,
    tasks: TaskStore,
    tools: Sequence[BaseTool] = (),
    kb: KnowledgeBase | None = None,
    kb_tool: BaseTool | None = None,
    structured_model: BaseChatModel | None = None,
    workers: dict | None = None,
    today: Callable[[], date] = _today,
    settings: Settings | None = None,
):
    """`structured_model` (temperature 0) is used for routing and planning.
    `workers` lets tests replace the general/notes agents."""
    settings = settings or get_settings()
    structured_model = structured_model or model
    router_llm = structured_model.with_structured_output(Route)
    planner_llm = structured_model.with_structured_output(TaskPlan)

    def worker(worker_tools: list[BaseTool]):
        return create_agent(
            model,
            tools=worker_tools,
            middleware=[
                make_prompt_middleware(kb if settings.auto_retrieve else None, tasks),
                SummarizationMiddleware(
                    model,
                    trigger=("tokens", settings.summarize_after_tokens),
                    keep=("messages", settings.keep_recent_messages),
                ),
            ],
            context_schema=LucyContext,
            store=memory.store,
        )

    workers = workers or {
        # general: every read-only tool + memory + viewing tasks
        "general": worker([*tools, *MEMORY_TOOLS, *make_task_tools(tasks)]),
        # notes: only the knowledge base, so the model stays focused and cites
        "notes": worker([kb_tool] if kb_tool else []),
    }

    # ---------- nodes ----------

    def router(state: LucyState) -> dict:
        # Also resets the per-turn action fields from any earlier turn.
        return {
            "route": route_message(router_llm, state["messages"]),
            "plan": [],
            "plan_id": "",
            "question": None,
            "feedback": None,
            "attempts": 0,
            "decision": None,
            "results": [],
        }

    def plan(state: LucyState) -> dict:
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

    def check(state: LucyState) -> dict:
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

    def after_check(state: LucyState) -> str:
        if state.get("question"):
            return "respond"
        if state.get("feedback"):
            return "plan" if state["attempts"] < MAX_PLAN_ATTEMPTS else "respond"
        return "approve"

    def approve(state: LucyState) -> dict:
        current = {t.id: t for t in tasks.list_tasks()}
        actions = [TaskAction(**a) for a in state["plan"]]
        # The graph PAUSES here. The checkpointer saves everything; the run can be
        # resumed later (even after a restart) with Command(resume={...}).
        answer = interrupt({"type": "approval", "actions": [describe(a, current) for a in actions]})
        decision = answer.get("decision", "reject")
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

    def after_approve(state: LucyState) -> str:
        return {"approve": "execute", "revise": "plan"}.get(state["decision"], "respond")

    def execute(state: LucyState) -> dict:
        results = []
        for i, a in enumerate(state["plan"]):
            # op key = plan id + position: a retried or replayed step never applies twice
            results.append(tasks.apply(TaskAction(**a), f"{state['plan_id']}:{i}"))
        return {"results": results}

    def respond(state: LucyState) -> dict:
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

    # ---------- wiring ----------

    retry = RetryPolicy(max_attempts=3)  # network hiccups to Ollama, SQLite locks
    g = StateGraph(LucyState, context_schema=LucyContext)
    g.add_node("router", router, retry_policy=retry)
    g.add_node("general", workers["general"])
    g.add_node("notes", workers["notes"])
    g.add_node("plan", plan, retry_policy=retry)
    g.add_node("check", check)
    g.add_node("approve", approve)
    g.add_node("execute", execute, retry_policy=retry)  # safe to retry: idempotent
    g.add_node("respond", respond)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        lambda s: {"action": "plan"}.get(s["route"], s["route"]),
        ["general", "notes", "plan"],
    )
    g.add_edge("general", END)
    g.add_edge("notes", END)
    g.add_edge("plan", "check")
    g.add_conditional_edges("check", after_check, ["plan", "approve", "respond"])
    g.add_conditional_edges("approve", after_approve, ["execute", "plan", "respond"])
    g.add_edge("execute", "respond")
    g.add_edge("respond", END)

    return g.compile(checkpointer=memory.checkpointer, store=memory.store)
