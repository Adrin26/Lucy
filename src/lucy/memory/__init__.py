"""Phase 3: memory.

Short-term memory = the messages of one conversation (a "thread"), saved by a
checkpointer after every step.

Long-term memory = facts about the user that last across all threads, saved in a
store and added to the system prompt every turn.
"""
