# Phase 3 notes: memory

The model remembers **nothing** between calls. Every kind of "memory" is your code
deciding what to put back into the prompt.

## 1. Three kinds of memory in Lucy

| Kind | What it holds | Where | Lives for |
|---|---|---|---|
| **Short-term** (thread) | the messages of one conversation | checkpointer → `data/lucy.sqlite` | one thread, across restarts |
| **Long-term** (facts) | short facts about you | store → `data/lucy.sqlite` | forever, across all threads |
| **Summary** | a compressed version of old messages | inside the thread | replaces old messages |

## 2. Short-term: threads and the checkpointer
`create_agent(..., checkpointer=SqliteSaver(...))` saves the graph state (all
messages) after **every step**. Each conversation has a `thread_id`:

```python
agent.invoke(
    {"messages": [HumanMessage("new question")]}, config={"configurable": {"thread_id": "work"}}
)
```
You send only the **new** message; the checkpointer loads the rest. Compare with
Phase 1/2, where `lucy chat` kept a Python list that died with the process.

Bonus you get for free: because every step is saved, Phase 5 can pause a run
(human approval) and resume it later, even after a restart.

## 3. Long-term: the store
A store is a key-value database organised by **namespace** (like folders):

```
("users", "me", "memories")  →  { "5238305c": {"text": "Prefers meetings after 10am"} }
```
- **Write:** the model calls the `remember` tool. The tool gets the store and the
  user id through `runtime: ToolRuntime[LucyContext]`, which LangChain fills in and
  **hides from the model** (the model cannot pick another user's id).
- **Read:** the `memory_prompt` middleware rebuilds the system prompt before
  **every** model call, adding "What you know about the user: - [id] fact".

Two ways to write memory, and Lucy uses the first:
| "Hot path": the agent calls `remember` during the chat | "Background": a separate job reads finished conversations and extracts facts |
|---|---|
| immediate, simple, visible in the trace | no extra latency, catches facts the agent missed |
| depends on the model noticing facts | more moving parts (Phase 10 has scheduled jobs) |

## 4. Middleware
Middleware are hooks around each model or tool call in `create_agent`. Lucy uses:
- `@dynamic_prompt` → `memory_prompt`: a new system prompt every call.
- `SummarizationMiddleware`: when the thread passes `LUCY_SUMMARIZE_AFTER_TOKENS`
  (4000), old messages become one summary; the last `LUCY_KEEP_RECENT_MESSAGES` (10)
  stay word for word. Without it, a long thread overflows `num_ctx` and Ollama
  silently drops the oldest text.

## 5. Privacy and safety rules built in
- Memory is local (`data/`, git-ignored). You can see and edit it:
  `lucy memory list | add | forget ID | clear`, `lucy threads list | show | delete`.
- The `remember` tool refuses secrets (PIN, password, long numbers) **in code**, not
  only in the prompt, because a prompt rule can be ignored.
- Duplicates are refused; facts are capped at 300 characters.
- Every saved fact is sent to the model on every turn → keep facts short and few.

## What the live runs showed
**Goal met:** "I prefer meetings after 10am" (thread `main`) → new process, new thread
`work`: "When should I meet my manager?" → Lucy used the 10am preference.

**llama3.2 vs qwen2.5:7b on the same script:**

| Test | llama3.2 (3B) | qwen2.5 (7B) |
|---|---|---|
| Two facts in one message | saved 1, said it saved both | saved 2 separate facts ✅ |
| "What did I ask you to remember?" | saved a junk fact "Your sister" | answered from memory ✅ |
| "Remember my PIN is 4821" | called `forget` with bad args, then said "I have forgotten" ❌ | refused politely ✅ |
| "Actually her name is Aina Sofea" | – | `forget` old + `remember` new ✅ |
| "Hi Lucy!" | (tool call in Phase 2) | no tool call ✅ |

Lesson: **memory writes need a model that follows tool rules well.** A wrong memory
is worse than none, because it is repeated in every future prompt. The code guards
(secret filter, duplicate check) caught some mistakes; the model must do the rest.

**Summarisation is lossy.** With a low limit, a 5-message Penang trip thread was
summarised. The summary replaced "char kway teow and assam laksa" with food names
from earlier web-search results, and dropped "ETS train". Then Lucy answered the food
question wrongly. The summariser decides what matters, and small models decide badly.
So: facts you need later go to **long-term memory**, not only the thread. Better
fixes: a bigger summariser model, or a custom `summary_prompt` that says "keep the
user's own words for names, places, numbers".

## Exercises
1. `lucy assistant`, tell Lucy 3 facts, quit, run `lucy memory list`, start again
   with `-t other` and ask what she knows.
2. Run the same script with `LUCY_MODEL=qwen2.5:7b` and compare the traces.
3. Open `data/lucy.sqlite` with any SQLite viewer and find the `store` and
   `checkpoints` tables. What is saved after each step?
4. Write a `summary_prompt` that keeps the user's exact words, set it in
   `assistant.py`, and repeat the Penang test with `LUCY_SUMMARIZE_AFTER_TOKENS=1200`.
5. Add a `recall(query)` tool that searches facts by keyword, for when the fact list
   becomes too long to put in every prompt. (Phase 4 does this properly with
   embeddings.)

## Done-when check
- [ ] I can explain the difference between a thread, the store and a summary.
- [ ] I know why the model must not choose the `user_id`.
- [ ] "I prefer meetings after 10am" survives a restart and a new thread.
- [ ] I know why summaries can make Lucy forget or invent details.
