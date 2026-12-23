"""Lucy as a supervisor with specialists (Phase 7).

    START → supervisor → chat | research | notes | tasks | apps → next ─┬─► (next step)
                                    ▲                                 └─► finish → END
                                    └──────────────── one step at a time ─┘

- The supervisor plans the steps once (structured output). Code runs them in order.
- Each specialist is its own graph (agents, and the tasks workflow) with its own prompt
  and tools. It sees only what it needs (see supervisor.step_input).
- Only the user's message and the final reply are saved in the conversation. Tool calls
  stay inside the specialist, so the conversation stays small.
"""

from collections.abc import Callable, Sequence
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from lucy.config import Settings, get_settings
from lucy.dates import local_today
from lucy.graph.planner import conversation
from lucy.graph.specialists import NAMES, build_specialists
from lucy.graph.state import LucyState
from lucy.graph.supervisor import (
    Check,
    Plan,
    Step,
    check_condition,
    combine,
    condition_of,
    plan_steps,
    step_input,
)
from lucy.knowledge.index import KnowledgeBase
from lucy.mcp.client import App
from lucy.memory.storage import Memory
from lucy.memory.tools import LucyContext
from lucy.tasks.store import TaskStore

# How many earlier plain turns a single-step specialist sees.
CONTEXT_TURNS = 6
# Steps one specialist may take (each model call and each tool round counts). A graph
# invoked inside a node does not inherit the caller's limit, so it is set here.
SPECIALIST_STEP_LIMIT = 25


def build_graph(
    model: BaseChatModel,
    *,
    memory: Memory,
    tasks: TaskStore,
    tools: Sequence[BaseTool] = (),
    kb: KnowledgeBase | None = None,
    kb_tool: BaseTool | None = None,
    apps: Sequence[App] = (),
    structured_model: BaseChatModel | None = None,
    specialists: dict | None = None,
    today: Callable[[], date] = local_today,
    settings: Settings | None = None,
):
    """`structured_model` (temperature 0) is used where precision matters more than
    style. `specialists` lets tests replace some or all of them."""
    settings = settings or get_settings()
    structured_model = structured_model or model
    supervisor_llm = structured_model.with_structured_output(Plan)
    check_llm = structured_model.with_structured_output(Check)
    connected = [a for a in apps if a.read or a.write]
    if specialists is None or set(specialists) != set(NAMES):
        built = build_specialists(
            model,
            structured_model,
            memory=memory,
            tasks=tasks,
            settings=settings,
            today=today,
            research_tools=tools,
            kb=kb,
            kb_tool=kb_tool,
            apps=apps,
        )
        specialists = built | (specialists or {})

    def supervisor(state: LucyState) -> dict:
        if only := state.get("only"):  # `--only NAME`: test one specialist alone
            text = str(state["messages"][-1].content)
            steps = [Step(agent=only, task=text)]
        else:
            steps = plan_steps(supervisor_llm, state["messages"], connected)
        return {"steps": [s.model_dump() for s in steps], "step": 0, "done": []}

    def make_node(name: str):
        specialist = specialists[name]

        def run(state: LucyState) -> dict:
            steps = [Step(**s) for s in state["steps"]]
            number = state["step"]
            step = steps[number]
            # A condition is decided by code and one yes/no call, not by the specialist.
            if condition := condition_of(step, number):
                verdict = check_condition(check_llm, condition, state["done"])
                if not verdict.met:
                    answer = f"Not done: {step.task.rstrip('.')}. {verdict.reason}"
                    entry = {"agent": name, "task": step.task, "answer": answer, "tools": []}
                    return {"done": [*state["done"], entry], "step": number + 1}
            recent = conversation(state["messages"], last=CONTEXT_TURNS)
            messages = step_input(step, number, len(steps), recent, state["done"])
            # The specialist runs as a subgraph. If it pauses for approval, this node
            # runs again on resume, and the specialist continues where it stopped.
            out = specialist.invoke(
                {"messages": messages}, {"recursion_limit": SPECIALIST_STEP_LIMIT}
            )
            new = out["messages"][len(messages) :]
            reply = out["messages"][-1]
            used = [c["name"] for m in new for c in getattr(m, "tool_calls", None) or []]
            answer = str(reply.content) if isinstance(reply, AIMessage) else ""
            entry = {"agent": name, "task": step.task, "answer": answer, "tools": used}
            return {"done": [*state["done"], entry], "step": number + 1}

        return run

    def next_step(state: LucyState) -> str:
        if state["step"] < len(state["steps"]):
            return state["steps"][state["step"]]["agent"]
        return "finish"

    def finish(state: LucyState) -> dict:
        return {"messages": [combine(state["done"])]}

    g = StateGraph(LucyState, context_schema=LucyContext)
    # The model retries by itself: do not multiply its waits during an outage.
    retry = RetryPolicy(max_attempts=3, retry_on=lambda e: not isinstance(e, ConnectionError))
    g.add_node("supervisor", supervisor, retry_policy=retry)
    for name in NAMES:
        # No retry policy: a specialist may have written something before failing.
        g.add_node(name, make_node(name))
        g.add_conditional_edges(name, next_step, [*NAMES, "finish"])
    g.add_node("finish", finish)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", next_step, list(NAMES))
    g.add_edge("finish", END)
    return g.compile(checkpointer=memory.checkpointer, store=memory.store)
