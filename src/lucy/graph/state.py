"""The state that flows through Lucy's main graph. The checkpointer saves it after
every node. Each specialist has its own state inside (see tasks_flow.TaskFlowState)."""

from langgraph.graph import MessagesState


class LucyState(MessagesState):
    # `messages` (from MessagesState) uses the add_messages reducer: nodes return new
    # messages and they are appended. Only user messages and final replies go here.
    steps: list[dict]  # the supervisor's plan: [{"agent": ..., "task": ...}]
    step: int  # index of the next step to run
    done: list[dict]  # finished steps: agent, task, answer, tools
    outside: bool  # True after a specialist read notes, the web or an app; it stays True
    only: str | None  # run one named specialist, skipping the supervisor
