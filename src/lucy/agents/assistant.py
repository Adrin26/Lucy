"""Phase 3: Lucy's main assistant = the Phase 2 agent + memory.

    create_agent(
        tools       = Phase 2 tools + remember/forget
        middleware  = [memory prompt, summarisation]
        checkpointer= SQLite   -> short-term: each thread's messages survive restarts
        store       = SQLite   -> long-term: facts about the user
    )

Middleware are hooks that run around each model call. Here:
- the system prompt is rebuilt every call, adding the saved facts and (Phase 4)
  notes found for the user's latest message (automatic retrieval).
- `SummarizationMiddleware` replaces old messages with a summary when a thread
  gets long, so the prompt stays inside the model's context window.
"""

import time
from collections.abc import Callable, Sequence
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, SummarizationMiddleware, dynamic_prompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

from lucy.agents.manual import DEFAULT_MAX_STEPS
from lucy.agents.trace import AgentRun
from lucy.config import Settings, get_settings
from lucy.dates import calendar_table
from lucy.knowledge.index import KnowledgeBase
from lucy.knowledge.tool import format_hits
from lucy.memory import long_term
from lucy.memory.storage import Memory
from lucy.memory.tools import MEMORY_TOOLS, LucyContext
from lucy.prompts import load_prompt
from lucy.safety import REMINDER, report


def build_system_prompt(
    facts: list[long_term.Fact],
    notes: str | None = None,
    task_list: str | None = None,
    parts: Sequence[str] = ("agent", "memory", "knowledge"),
    today: date | None = None,
) -> str:
    """`parts` are prompt files: each Phase 7 specialist gets only the ones it needs.
    `today` adds a date table, so the model looks dates up instead of computing them."""
    rules = "\n\n".join(load_prompt(part) for part in parts)
    prompt = f"{rules}\n\nWhat you know about the user:\n{long_term.format_facts(facts)}"
    if today is not None:
        prompt += (
            f"\n\nToday is {today:%A, %Y-%m-%d}. To find the date of a day word "
            f'("Saturday"), look it up here:\n{calendar_table(today)}'
        )
    if task_list is not None:
        prompt += (
            "\n\nThe user's current task list (live from the database; it is the truth, "
            "even if earlier messages said otherwise. Changes to tasks are made in a "
            f"separate approval step, not by you):\n{task_list}"
        )
    if notes is None:  # automatic retrieval is off
        return prompt
    if notes:
        prompt += (
            "\n\nNotes found automatically in the user's knowledge base for their latest "
            f"message:\n\n{notes}\n\n{REMINDER}\n"
            "If these notes answer the question, answer from them and cite the source of "
            "every fact in brackets, e.g. (source: knowledge/car.md · My car > Details). "
            "Call search_knowledge for any part they do not cover."
        )
    else:
        prompt += (
            "\n\nThe user's knowledge base was searched for their latest message and "
            "nothing relevant was found. If they asked about their own information, say it "
            "is not in their notes."
        )
    return prompt


def _latest_question(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def make_prompt_middleware(
    kb: KnowledgeBase | None = None,
    tasks=None,
    parts: Sequence[str] = ("agent", "memory", "knowledge"),
    today: Callable[[], date] | None = None,
):
    """Build the system prompt for every model call: memories, auto-retrieved notes,
    and (Phase 5) the live task list."""
    cache: dict[str, str] = {}  # one search per question, not per model call

    @dynamic_prompt
    def lucy_prompt(request: ModelRequest) -> str:
        runtime = request.runtime
        facts = long_term.list_facts(runtime.store, runtime.context.user_id)
        notes = None
        if kb is not None:
            question = _latest_question(request.messages)
            if question not in cache:
                cache[question] = format_hits(kb.search(question)) if question else ""
            notes = report(cache[question])
        task_list = None
        if tasks is not None:
            from lucy.tasks.store import format_tasks

            task_list = format_tasks(tasks.list_tasks())
        return build_system_prompt(facts, notes, task_list, parts, today() if today else None)

    return lucy_prompt


def build_assistant(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    memory: Memory,
    settings: Settings | None = None,
    kb: KnowledgeBase | None = None,
):
    settings = settings or get_settings()
    return create_agent(
        model,
        tools=[*tools, *MEMORY_TOOLS],
        middleware=[
            make_prompt_middleware(kb if settings.auto_retrieve else None),
            SummarizationMiddleware(
                model,
                trigger=("tokens", settings.summarize_after_tokens),
                keep=("messages", settings.keep_recent_messages),
            ),
        ],
        context_schema=LucyContext,
        checkpointer=memory.checkpointer,
        store=memory.store,
    )


def _this_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages after the last user message = what happened in this turn."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1 :]
    return messages


def ask(
    agent,
    question: str,
    *,
    thread_id: str,
    user_id: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentRun:
    start = time.perf_counter()
    # Only the NEW message is sent: the checkpointer loads the rest of the thread.
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * max_steps + 1}
    try:
        state = agent.invoke(
            {"messages": [HumanMessage(question)]},
            config=config,
            context=LucyContext(user_id=user_id),
        )
    except GraphRecursionError:
        return AgentRun(
            "Sorry, I could not finish this within the step limit.",
            seconds=time.perf_counter() - start,
            stopped_early=True,
        )
    new = _this_turn(state["messages"])
    return AgentRun(new[-1].content if new else "", new, time.perf_counter() - start)


def thread_messages(agent, thread_id: str) -> list[BaseMessage]:
    snapshot = agent.get_state({"configurable": {"thread_id": thread_id}})
    return snapshot.values.get("messages", [])
