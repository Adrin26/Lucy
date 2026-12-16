"""Phase 2: the same agent, using LangChain's `create_agent`.

`create_agent` builds the loop from manual.py for you, as a LangGraph graph:

    model ──(tool calls?)──► tools ──► model ──(no tool calls)──► END

You get the same behaviour plus features you will use later: streaming, memory
(checkpointer, Phase 3), human approval (Phase 5) and middleware.
"""

import time
from collections.abc import Sequence

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

from lucy.agents.manual import DEFAULT_MAX_STEPS
from lucy.agents.trace import AgentRun
from lucy.prompts import load_prompt


def build_agent(model: BaseChatModel, tools: Sequence[BaseTool]):
    return create_agent(model, tools=list(tools), system_prompt=load_prompt("agent"))


def run_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    question: str,
    *,
    history: Sequence[BaseMessage] = (),
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentRun:
    start = time.perf_counter()
    agent = build_agent(model, tools)
    inputs = {"messages": [*history, HumanMessage(question)]}
    # Each model call and each tool round is one graph step; this caps the loop.
    config = {"recursion_limit": 2 * max_steps + 1}

    try:
        state = agent.invoke(inputs, config=config)
    except GraphRecursionError:
        return AgentRun(
            "Sorry, I could not finish this within the step limit.",
            seconds=time.perf_counter() - start,
            stopped_early=True,
        )

    new = state["messages"][len(history) :]
    return AgentRun(new[-1].content, new, time.perf_counter() - start)
