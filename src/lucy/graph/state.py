"""The state that flows through Lucy's graph. Every node reads it and returns
updates to some of its keys. The checkpointer saves it after every node."""

from langgraph.graph import MessagesState


class LucyState(MessagesState):
    # `messages` (from MessagesState) uses the add_messages reducer: nodes return
    # new messages and they are appended, not overwritten.
    route: str  # general | notes | action
    plan: list[dict]  # proposed TaskActions (JSON)
    plan_id: str  # makes execution idempotent (op key = plan_id:index)
    question: str | None  # planner asks the user instead of guessing
    feedback: str | None  # user's change request or validation errors
    attempts: int  # planning attempts this turn
    decision: str | None  # approve | reject | revise
    results: list[dict]  # what execute did
