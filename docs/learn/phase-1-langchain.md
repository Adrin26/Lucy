# Phase 1 notes: LangChain basics

## 1. Chat model: one interface for every provider
`ChatOllama`, `ChatAnthropic`, `ChatOpenAI` all extend `BaseChatModel`.
Lucy builds the model in **one place** (`lucy/llm/models.py`) and the rest of the
code only uses the shared interface. Changing provider = change that function and
one line in `.env`.

Compare with Phase 0 (`lucy/llm/client.py`): there you built the messages list and
read `response.message.content` yourself. `ChatOllama` does exactly that for you and
returns an `AIMessage`.

## 2. Runnable: the building block
Every LangChain part (prompt, model, parser, your own function) is a **Runnable**.
All Runnables have the same methods:

| Method | What it does |
|---|---|
| `.invoke(x)` | one input → one output |
| `.stream(x)` | one input → output in chunks as they arrive |
| `.batch([x, y])` | many inputs, run in parallel |
| `.ainvoke` / `.astream` | async versions (used in Phase 9 with FastAPI) |

Any Python function becomes a Runnable with `RunnableLambda(func)`. The tests use
this to fake a model.

## 3. LCEL: joining Runnables with `|`
```python
chain = prompt | model | StrOutputParser()
```
Data flows left to right:

```
{"input": "hi"}  →  ChatPromptTemplate  →  [SystemMessage, HumanMessage]
                 →  ChatOllama          →  AIMessage("Hello!")
                 →  StrOutputParser     →  "Hello!"
```
The chain is itself a Runnable, so `chain.stream(...)` streams the whole pipeline.

## 4. Prompt templates
`ChatPromptTemplate.from_messages([...])` turns a dict of variables into messages.
- `("human", "{input}")` fills `{input}` from the dict.
- `MessagesPlaceholder("history")` inserts a list of earlier messages. This is how
  `lucy chat` gives the model a short memory.
- Braces in prompt files must be escaped (`{{ }}`), so `chains.py` does that.

## 5. Structured output
```python
model.with_structured_output(TodoList)
```
LangChain sends the Pydantic class as a JSON schema (Ollama's `format` field), then
parses and **validates** the reply into a `TodoList` object. Field `description`s are
instructions to the model, so write them carefully (`lucy/schemas.py`).

## 6. Memory in the chat loop (a preview of Phase 3)
The model remembers nothing. `lucy chat` keeps a Python list of messages and sends
the last 20 every turn. Restart the app and it forgets. Phase 3 fixes this.

## What the live run showed (keep these in mind)
1. **Persona vs instructions.** The "sadistic" persona made llama3.2 ignore a direct
   instruction ("reply with the word pong", it answered "*shrugs*"). Strong
   personality text competes with task instructions, and small models lose the
   balance first. That is why the summarise and to-do chains use their own,
   neutral system prompts.
2. **Hallucination.** Asked "what is LangChain?", llama3.2 said "a web3 framework"
   (wrong), even though the prompt says "say so if you are not sure". Small models
   are overconfident. Phase 4 (RAG) and Phase 8 (evals) are the real fixes.
3. **Schema ≠ instructions followed.** The summary schema asks for 3–5 key points;
   llama3.2 returned 1. The JSON was *valid*, but the content was not what we asked.
   If you need a hard rule, enforce it in Pydantic (`min_length=3`) and handle
   the error, or try a larger model (`LUCY_MODEL=qwen2.5:7b`).
4. **Tests for LLM apps.** Unit tests check the plumbing with fake models (fast,
   free, repeatable). Live tests (`uv run pytest -m live`) only check shape.
   "Is the answer good?" is measured with evals in Phase 8.

## Exercises
1. Run `uv run lucy ask --raw "hi"` and `uv run lucy ask "hi"`. Read both code paths.
   What does LangChain do for you?
2. Set `LUCY_MODEL=qwen2.5:7b` in `.env` and rerun `summarize` and `todo`. Compare.
3. Add `min_length=3` to `Summary.key_points` and see what happens with llama3.2.
4. Add a new chain: `lucy reply "email text"` that drafts a polite email reply,
   returning `{subject, body}`.
5. Use `.batch()` to summarise three texts at once and time it against three
   `.invoke()` calls.

## Done-when check
- [ ] I can explain what a Runnable is and name its methods.
- [ ] I can trace data through `prompt | model | parser`.
- [ ] I can switch the model by changing only `.env`.
- [ ] I know why structured output can be valid JSON and still wrong.
