# Phase 2 notes: tools and the first agent

## 1. What "tool calling" really is
The model **never runs anything**. It only *asks* for a tool, by replying with a
structured request instead of text:

```python
AIMessage(
    content="",
    tool_calls=[
        {"name": "get_weather_forecast", "args": {"city": "Kuala Lumpur", "days": 2}, "id": "c1"}
    ],
)
```
**Your code** runs the tool and sends the result back as a `ToolMessage` with the
same `id`. The model then reads the result and continues.

How does the model know the tools? `model.bind_tools(tools)` sends a JSON schema
for each tool with every request: its name, its **docstring** (when to use it), and its
typed arguments. Look at one:

```powershell
uv run python -c "from lucy.tools import calculator; print(calculator.tool_call_schema.model_json_schema())"
```
So the **docstring is a prompt**. A vague docstring = a tool used at the wrong time.

## 2. The agent loop (ReAct)
See `src/lucy/agents/manual.py`. The whole idea is about 15 lines:

```
messages = [system, user question]
repeat (max N times):
    reply = model(messages + tool schemas)        # Reason
    if reply has no tool calls: return reply      # done
    for each tool call:
        result = run the tool                     # Act
        messages += [reply, ToolMessage(result)]  # Observe
```
An **agent** = a model in a loop that decides its own next step. A **chain** (Phase 1)
= steps fixed by you. Use a chain when you know the steps; an agent when you don't.

## 3. Hand-made loop vs `create_agent`
`lucy agent --engine manual` and `--engine prebuilt` gave the **same** tool calls and
token counts on the weather question, because `create_agent` builds the same loop as a
LangGraph graph:

```
model ──(tool calls?)──► tools ──► model ──(no tool calls)──► END
```
Why use the prebuilt one? It adds what you'd otherwise write yourself later:
streaming, memory with checkpointers (Phase 3), human approval (Phase 5), middleware.
Why write the manual one? So that when the prebuilt agent misbehaves, you know what
is happening inside.

## 4. Design rules applied to Lucy's tools
| Rule | Where |
|---|---|
| Tools return errors as text, never crash the loop, so the model can retry or explain | every tool, `run_tool()` |
| Never `eval()` model output; parse and allow-list | `calculator.py` uses `ast` |
| Timeouts on every network call | weather, search (10 s) |
| Clamp arguments the model controls | `days` 1–7, `max_results` 1–8 |
| Step limit, so a confused model can't loop forever | `max_steps=6` |
| Track model calls, tool calls, tokens, time | `AgentRun`, shown with `-v` |
| Tools are tested without network (fake transport) | `tests/test_tools.py` |

## 5. Why the model needs tools at all
| Model weakness | Tool |
|---|---|
| Bad at arithmetic | `calculator` |
| No clock: doesn't know "today" | `get_current_datetime` |
| Knowledge is old and stops at a date | `web_search`, `get_weather_forecast` |
| Makes things up (Phase 1: "LangChain is web3") | `web_search`: now it answered correctly, from Wikipedia |

## What the live run showed
1. **Phase 2 goal met.** "Weather in KL tomorrow + umbrella?" → Lucy called the forecast
   tool with `days=2` and recommended an umbrella. Both engines.
2. **Over-eager tools.** "Hi, how are you?" still made llama3.2 call
   `get_current_datetime`, even though the prompt says not to for small talk. Harmless
   here (one wasted call, ~1 s), but with paid or slow tools it costs real money/time.
   qwen2.5:7b did not do this in the probe.
3. **Hallucination around tool results.** One weather answer mentioned "the day after
   tomorrow (Dec 18)", but the tool only returned Dec 16 and 17. Tools reduce made-up
   facts; they don't remove them. The model can still add details next to real data.
4. **Argument mistakes.** In the probe, qwen2.5 asked for `days=1` for "tomorrow"
   (which only covers today). The fix was a rule in `prompts/agent.md`. Watch the
   trace (`-v`): most agent bugs are visible there.
5. **Cost of tools.** A tool round doubles the model calls, and the tool schemas add
   ~800 input tokens to *every* call. More tools = more tokens and more confusion for
   small models. Keep the tool list short and relevant.

## Exercises
1. Run the same question with `-v` on both engines and compare the traces.
2. Set `LUCY_MODEL=qwen2.5:7b` and run "Hi, how are you?" with `-v`. Does it call a tool?
3. Remove the "tomorrow" rule from `prompts/agent.md` and test the weather question
   again with qwen2.5. Then put it back.
4. Ask a two-step question: "How many days until 31 Dec, and what is that times 24?"
   Count the model calls in the trace.
5. Add a new tool `convert_currency(amount, from, to)` using the free
   `https://open.er-api.com/v6/latest/MYR` API. Write a test with a fake transport first.
6. Break a tool on purpose (raise an exception) and watch how the agent reacts.

## Done-when check
- [ ] I can explain who runs a tool (not the model) and what `tool_call_id` is for.
- [ ] I can write the agent loop from memory.
- [ ] I know when to use a chain and when to use an agent.
- [ ] The KL weather + umbrella question works with `-v` showing a forecast call.
