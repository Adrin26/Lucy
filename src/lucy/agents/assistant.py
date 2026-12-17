"""Phase 3: Lucy's main assistant = the Phase 2 agent + memory.

    create_agent(
        tools       = Phase 2 tools + remember/forget
        middleware  = [memory prompt, summarisation]
        checkpointer= SQLite   -> short-term: each thread's messages survive restarts
        store       = SQLite   -> long-term: facts about the user
    )

Middleware are hooks that run around each model call. Here:
- `memory_prompt` rebuilds the system prompt every call, adding the saved facts.
- `SummarizationMiddleware` replaces old messages with a summary when a thread
  gets long, so the prompt stays inside the model's context window.
"""

import time
from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, SummarizationMiddleware, dynamic_prompt
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

from lucy.agents.manual import DEFAULT_MAX_STEPS
from lucy.agents.trace import AgentRun
from lucy.config import Settings, get_settings
from lucy.memory import long_term
from lucy.memory.storage import Memory
from lucy.memory.tools import MEMORY_TOOLS, LucyContext
from lucy.prompts import load_prompt


def build_system_prompt(facts: list[long_term.Fact]) -> str:
    return (
        f"{load_prompt('agent')}\n\n{load_prompt('memory')}\n\n"
        f"What you know about the user:\n{long_term.format_facts(facts)}"
    )


@dynamic_prompt
def memory_prompt(request: ModelRequest) -> str:
    runtime = request.runtime
    facts = long_term.list_facts(runtime.store, runtime.context.user_id)
    return build_system_prompt(facts)


def build_assistant(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    memory: Memory,
    settings: Settings | None = None,
):
    settings = settings or get_settings()
    return create_agent(
        model,
        tools=[*tools, *MEMORY_TOOLS],
        middleware=[
            memory_prompt,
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
