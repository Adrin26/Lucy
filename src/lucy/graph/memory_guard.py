"""The chat specialist may only say "I've noted that" when the memory really changed.

Told "I'm vegetarian now", qwen2.5 answered "I've noted that" without calling `remember`:
the user believes it, and Lucy has forgotten it in the next conversation."""

import re
from dataclasses import replace

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import HumanMessage, ToolMessage

from lucy.graph.apps import _QUESTION, _turn

MEMORY_WRITES = {"remember", "forget"}
NOT_SAVED = "[Nothing was changed in my memory for this message.]"
_NUDGE = (
    "You called no tool, so your memory did not change. Call `remember` or `forget` for it now."
)
# "Noted.", "I've noted that", "I'll keep that in mind"; not "I have not saved it".
_CLAIM = re.compile(
    r"^\W*(duly )?(noted|remembered|saved)\b"
    r"|\b(i've|i have|i'll|i will|has been|have been|is now)\s+(?!not\b|never\b)(\w+\s+)?"
    r"(noted|saved|stored|recorded|remember|remembered|forget|forgot|forgotten|removed|deleted"
    r"|updated|keep (that|this|it) in mind|made a note)\b",
    re.I,
)


class MemoryGuard(AgentMiddleware):
    """A claim without a tool call: ask once for the call. If it still does not come, code
    adds the truth to the answer."""

    def wrap_model_call(self, request: ModelRequest, handler):
        response = handler(request)
        reply = response.result[-1]
        turn = _turn(request.messages)
        if (
            getattr(reply, "tool_calls", None)
            or not _CLAIM.search(str(reply.content))
            or _QUESTION.match(str(turn[0].content))  # "what have you saved about me?"
            or any(isinstance(m, ToolMessage) and m.name in MEMORY_WRITES for m in turn)
        ):
            return response
        # The extra messages are only in this request; they are not saved in the thread.
        messages = [*request.messages, reply, HumanMessage(_NUDGE)]
        second = handler(request.override(messages=messages))
        calls = getattr(second.result[-1], "tool_calls", None) or []
        if any(c["name"] in MEMORY_WRITES for c in calls):
            return second
        reply = reply.model_copy(update={"content": f"{reply.content}\n{NOT_SAVED}"})
        return replace(response, result=[*response.result[:-1], reply])
