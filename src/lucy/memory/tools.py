"""Tools that let the agent write to long-term memory.

`runtime: ToolRuntime` is filled in by LangChain, not by the model: it is hidden
from the tool schema. It gives the tool the store and the run's context (user_id).
"""

from dataclasses import dataclass

from langchain.tools import ToolRuntime, tool

from lucy.memory import long_term


@dataclass
class LucyContext:
    """Per-run data the agent needs but the model must not control."""

    user_id: str
    said: str = ""  # the user's own messages in this conversation
    outside: bool = False  # this conversation has read text that the user did not write


@tool
def remember(fact: str, runtime: ToolRuntime[LucyContext]) -> str:
    """Save a lasting fact about the user to long-term memory, so you know it in
    future conversations. Use it when the user tells you a preference, a routine,
    a relationship, or asks you to remember something. Write the fact as one short
    sentence about the user, e.g. "Prefers meetings after 10am".
    Do not save temporary things (today's mood) or secrets.
    """
    reason = long_term.check_fact(fact)
    if reason:
        return f"Not saved: {reason}."
    if existing := long_term.find_duplicate(runtime.store, runtime.context.user_id, fact):
        return f"Already remembered [{existing.id}]: {existing.text}"
    saved = long_term.add_fact(runtime.store, runtime.context.user_id, fact)
    return f"Saved to memory [{saved.id}]: {saved.text}"


@tool
def forget(fact_id: str, runtime: ToolRuntime[LucyContext]) -> str:
    """Delete a fact from long-term memory by its id (the code in [brackets] in the
    memory list). Use it when the user says something you remember is wrong or
    asks you to forget it.
    """
    if long_term.delete_fact(runtime.store, runtime.context.user_id, fact_id.strip("[] ")):
        return f"Forgot [{fact_id}]."
    return f"Error: no memory with id '{fact_id}'."


MEMORY_TOOLS = [remember, forget]
