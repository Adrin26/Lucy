"""Phase 2: the agent loop, written by hand.

This is the whole idea of an "agent":

    1. Send the conversation + the list of tools to the model.
    2. If the reply asks for tool calls: run each tool, add the results
       to the conversation, and go back to 1.
    3. If the reply is plain text: that is the final answer. Stop.

It is called ReAct: the model Reasons, Acts (tool call), Observes (tool result).
A step limit stops a confused model from looping forever.
"""

import time
from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from lucy.agents.trace import AgentRun
from lucy.prompts import load_prompt

DEFAULT_MAX_STEPS = 6


def run_tool(tools_by_name: dict[str, BaseTool], call: dict) -> ToolMessage:
    """Run one tool call. Errors go back to the model as text, so it can recover."""
    tool = tools_by_name.get(call["name"])
    if tool is None:
        content = f"Error: there is no tool called '{call['name']}'. Use one of: " + ", ".join(
            tools_by_name
        )
    else:
        try:
            content = str(tool.invoke(call["args"]))
        except Exception as e:  # bad arguments, bugs: report, don't crash the agent
            content = f"Error: {type(e).__name__}: {e}"
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])


def run_agent(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    question: str,
    *,
    history: Sequence[BaseMessage] = (),
    max_steps: int = DEFAULT_MAX_STEPS,
    on_step: Callable[[BaseMessage], None] | None = None,
) -> AgentRun:
    start = time.perf_counter()
    model_with_tools = model.bind_tools(tools)  # sends the tool schemas with each call
    tools_by_name = {t.name: t for t in tools}

    messages: list[BaseMessage] = [
        SystemMessage(load_prompt("agent")),
        *history,
        HumanMessage(question),
    ]
    new_from = len(messages) - 1  # report only this turn's messages

    for _ in range(max_steps):
        reply: AIMessage = model_with_tools.invoke(messages)  # 1. think
        messages.append(reply)
        if on_step:
            on_step(reply)

        if not reply.tool_calls:  # 3. no tool needed: final answer
            return AgentRun(reply.content, messages[new_from:], time.perf_counter() - start)

        for call in reply.tool_calls:  # 2. act, then observe
            result = run_tool(tools_by_name, call)
            messages.append(result)
            if on_step:
                on_step(result)

    return AgentRun(
        "Sorry, I could not finish this within the step limit.",
        messages[new_from:],
        time.perf_counter() - start,
        stopped_early=True,
    )
