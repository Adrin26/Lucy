"""What an agent run did: answer, steps, tool calls, tokens and time."""

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


@dataclass
class AgentRun:
    answer: str
    messages: list[BaseMessage] = field(default_factory=list)
    seconds: float = 0.0
    stopped_early: bool = False  # hit the step limit

    @property
    def tool_calls(self) -> list[dict]:
        return [c for m in self.messages if isinstance(m, AIMessage) for c in m.tool_calls]

    @property
    def model_calls(self) -> int:
        return sum(isinstance(m, AIMessage) for m in self.messages)

    @property
    def tokens(self) -> tuple[int, int]:
        usage = [
            m.usage_metadata for m in self.messages if isinstance(m, AIMessage) and m.usage_metadata
        ]
        return sum(u["input_tokens"] for u in usage), sum(u["output_tokens"] for u in usage)

    def format_trace(self) -> str:
        lines = []
        for m in self.messages:
            if isinstance(m, AIMessage):
                for c in m.tool_calls:
                    lines.append(f"  → call {c['name']}({c['args']})")
            elif isinstance(m, ToolMessage):
                first = str(m.content).splitlines()[0] if m.content else ""
                more = " …" if "\n" in str(m.content) else ""
                lines.append(f"  ← {m.name}: {first[:100]}{more}")
        tin, tout = self.tokens
        lines.append(
            f"  [{self.model_calls} model calls | {len(self.tool_calls)} tool calls | "
            f"tokens in={tin} out={tout} | {self.seconds:.1f}s"
            f"{' | STOPPED: step limit' if self.stopped_early else ''}]"
        )
        return "\n".join(lines)
