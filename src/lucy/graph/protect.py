"""Phase 11: rules around the tools of the specialists. They hold when the model is fooled."""

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import interrupt

from lucy.graph.memory_guard import MEMORY_WRITES
from lucy.memory import long_term
from lucy.safety import HIDDEN, clean, redact, unsaid

REFUSED = "User rejected the tool call"  # what the approval middleware of LangChain writes


class AuditWrites(AgentMiddleware):
    """Write down every change: before it runs, and how it ended. And every refused one: many
    of those can mean that some text keeps giving Lucy orders."""

    def __init__(self, audit, names: set[str], describe):
        super().__init__()
        self.audit, self.names, self.describe = audit, names, describe

    def wrap_tool_call(self, request, handler):
        if request.tool_call["name"] not in self.names:
            return handler(request)
        with self.audit.around(self.describe(request.tool_call, request.state)) as result:
            answer = handler(request)
            result["text"] = str(getattr(answer, "content", "done"))
        return answer

    def after_agent(self, state, runtime) -> None:
        calls = {
            c["id"]: c for m in state["messages"] for c in getattr(m, "tool_calls", None) or []
        }
        for m in state["messages"]:
            refused = isinstance(m, ToolMessage) and str(m.content).startswith(REFUSED)
            if refused and (call := calls.get(m.tool_call_id)):
                self.audit.add(self.describe(call, state), "refused by the user")


class MemoryApproval(AgentMiddleware):
    """A fact goes into EVERY later prompt, so a planted one is worse than a planted task.

    Asking each time would be tiring. So Lucy asks only when both are true: this conversation
    has read outside text, and the fact has words that the user did not say."""

    def __init__(self, audit=None):
        super().__init__()
        self.audit = audit

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state, runtime) -> dict | None:
        last = state["messages"][-1]
        calls = [c for c in getattr(last, "tool_calls", None) or [] if c["name"] in MEMORY_WRITES]
        context = runtime.context
        if not calls or not getattr(context, "outside", False):
            return None
        facts = {f.id: f.text for f in long_term.list_facts(runtime.store, context.user_id)}
        actions = []
        for c in calls:
            if c["name"] == "remember":
                fact = clean(str(c["args"].get("fact", "")))
                if unsaid(fact, context.said):
                    actions.append(f'Remember about you: "{fact}"')
            else:
                fact = facts.get(str(c["args"].get("fact_id", "")).strip("[] "))
                # Named by the user = at least one of its words is theirs.
                if fact and len(unsaid(fact, context.said)) == len(unsaid(fact, "")):
                    actions.append(f'Forget about you: "{fact}"')
        if not actions:
            return None
        answer = interrupt({"type": "approval", "actions": actions})
        if answer.get("decision") == "approve":
            return None
        if self.audit:
            self.audit.add("; ".join(actions), "refused by the user")
        if answer.get("decision") == "revise":
            text = f"Not saved. The user wants a change: {answer.get('feedback')}"
            answers = [
                ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error")
                for c in last.tool_calls
            ]
            return {"messages": answers, "jump_to": "model"}
        # Same id: this replaces the message with the calls.
        stop = AIMessage("OK, my memory did not change.", id=last.id)
        return {"messages": [stop], "jump_to": "end"}


def describe_memory(call: dict, state=None) -> str:
    return f"{call['name']}: {call['args'].get('fact') or call['args'].get('fact_id')}"


class PrivateSearch(AgentMiddleware):
    """A search query leaves this computer. Hide secrets in it that the user did not type."""

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        query = call["args"].get("query")
        if call["name"] != "web_search" or not isinstance(query, str):
            return handler(request)
        said = getattr(request.runtime.context, "said", "") if request.runtime else ""
        safe = " ".join(redact(clean(query), said).replace(HIDDEN, " ").split())
        if not safe:
            return ToolMessage(
                "Error: this query has only private data. Search without it.",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        return handler(request.override(tool_call=call | {"args": call["args"] | {"query": safe}}))


def user_words(messages: list) -> str:
    """What the user typed in this conversation. Not the step's task: the supervisor wrote it."""
    return "\n".join(str(m.content) for m in messages if isinstance(m, HumanMessage))
