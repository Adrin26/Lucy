"""Phase 7: Lucy's specialists. Each has its own prompt and only the tools it needs.

| Name     | Does                                         | Tools                               |
|----------|----------------------------------------------|-------------------------------------|
| chat     | talk, remember facts, show the task list     | remember, forget, list_tasks, clock |
| research | web, weather, maths, time                    | web_search, weather, calculator,... |
| notes    | answers from the user's knowledge base       | search_knowledge (+ auto retrieval) |
| tasks    | changes tasks: a WORKFLOW, not an agent      | plan → check → approve → execute    |
| apps     | connected apps over MCP (calendar, files...) | the apps' tools; writes need a yes  |

Every specialist takes {"messages": [...]} and ends with an AIMessage, so each can be
run and tested on its own (`lucy assistant --only NAME`).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from lucy.agents.assistant import make_prompt_middleware
from lucy.config import Settings
from lucy.graph.apps import build_apps_worker
from lucy.graph.memory_guard import MEMORY_WRITES, MemoryGuard
from lucy.graph.planner import TaskPlan
from lucy.graph.protect import AuditWrites, MemoryApproval, PrivateSearch, describe_memory
from lucy.graph.tasks_flow import build_tasks_flow
from lucy.knowledge.index import KnowledgeBase
from lucy.mcp.client import App
from lucy.memory.storage import Memory
from lucy.memory.tools import MEMORY_TOOLS, LucyContext
from lucy.tasks.store import TaskStore
from lucy.tasks.tools import make_task_tools
from lucy.tools import get_current_datetime


@dataclass(frozen=True)
class Specialist:
    name: str
    job: str  # what the supervisor reads to choose


SPECIALISTS = [
    Specialist(
        "chat",
        "greetings, small talk, thanks; remembering or forgetting facts about the user; "
        "what Lucy remembers; SHOWING the task list",
    ),
    Specialist(
        "research",
        "facts from the web, news, prices, public dates and holidays, weather forecasts, "
        "maths and unit conversion, the current date or time",
    ),
    Specialist(
        "notes",
        "the user's OWN saved notes and documents: their car, trips, budgets, recipes, "
        "goals, warranties, anything they wrote down",
    ),
    Specialist(
        "tasks",
        "CHANGING the task list: add a task, remind me to do something, mark done, "
        "delete, move or rename a task. One step can make several task changes.",
    ),
    Specialist(
        "apps",
        "the calendar and other connected apps: see, book, move or cancel meetings, "
        "appointments and events; find free time. One step can do several bookings.",
    ),
]
NAMES = tuple(s.name for s in SPECIALISTS)


def build_specialists(
    model: BaseChatModel,
    structured_model: BaseChatModel,
    *,
    memory: Memory,
    tasks: TaskStore,
    settings: Settings,
    today: Callable[[], date],
    research_tools: Sequence[BaseTool] = (),
    kb: KnowledgeBase | None = None,
    kb_tool: BaseTool | None = None,
    apps: Sequence[App] = (),
) -> dict:
    def agent(name: str, tools: list[BaseTool], parts: Sequence[str], kb=None, guards=()):
        return create_agent(
            model,
            tools=tools,
            middleware=[make_prompt_middleware(kb, None, parts, today), *guards],
            context_schema=LucyContext,
            store=memory.store,
            name=name,
        )

    return {
        "chat": agent(
            "chat",
            [*MEMORY_TOOLS, *make_task_tools(tasks), get_current_datetime],
            ("chat", "memory"),
            guards=[
                MemoryGuard(),
                MemoryApproval(tasks.audit),
                AuditWrites(tasks.audit, MEMORY_WRITES, describe_memory),
            ],
        ),
        "research": agent(
            "research", list(research_tools), ("research",), guards=[PrivateSearch()]
        ),
        "notes": agent(
            "notes",
            [kb_tool] if kb_tool else [],
            ("knowledge",),
            kb=kb if settings.auto_retrieve else None,
        ),
        # Precise jobs use the temperature-0 model.
        "tasks": build_tasks_flow(structured_model.with_structured_output(TaskPlan), tasks, today),
        "apps": build_apps_worker(
            structured_model, apps, settings, memory.store, today, tasks.audit
        ),
    }
