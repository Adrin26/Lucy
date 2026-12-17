"""Command-line entry point.

uv run lucy chat                     # interactive chat (streaming)
uv run lucy ask "question"           # one question (streaming)
uv run lucy ask --raw "question"     # Phase 0: raw Ollama call, no LangChain
uv run lucy summarize "long text"    # structured summary
uv run lucy todo "messy notes"       # structured to-do list
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import ollama
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from lucy.chains import build_chat_chain, build_summarize_chain, build_todo_chain
from lucy.config import get_settings
from lucy.knowledge.index import KnowledgeBaseBusyError
from lucy.llm.models import get_chat_model
from lucy.schemas import Summary, TodoList

# Keep the last N messages in the chat. Older ones are dropped so the prompt
# stays inside the model's context window. (Phase 3 replaces this with real memory.)
MAX_HISTORY = 20


# ---------- helpers ----------


def _read_text(args: argparse.Namespace) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.text:
        return " ".join(args.text)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Give text, --file PATH, or pipe text in.")


def _stream(chain, inputs: dict) -> str:
    """Print chunks as they arrive and return the full text."""
    parts = []
    for chunk in chain.stream(inputs):
        print(chunk, end="", flush=True)
        parts.append(chunk)
    print()
    return "".join(parts)


def _print_structured(result: BaseModel, as_json: bool) -> None:
    if as_json:
        print(result.model_dump_json(indent=2))
    elif isinstance(result, Summary):
        print(f"# {result.title}\n\n{result.summary}\n")
        for point in result.key_points:
            print(f"- {point}")
    elif isinstance(result, TodoList):
        marks = {"high": "!!!", "medium": "!! ", "low": "!  "}
        for task in result.tasks:
            due = f"  (due: {task.due})" if task.due else ""
            print(f"[ ] {marks[task.priority]} {task.title}{due}")


# ---------- commands ----------


def cmd_chat(args: argparse.Namespace) -> None:
    chain = build_chat_chain(get_chat_model())
    history: list[BaseMessage] = []
    print(f"Lucy ({get_settings().model}). Type /reset to clear, /exit to quit.\n")
    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return
        if user == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue

        print("lucy > ", end="", flush=True)
        reply = _stream(chain, {"history": history[-MAX_HISTORY:], "input": user})
        print()
        history += [HumanMessage(user), AIMessage(reply)]


def cmd_ask(args: argparse.Namespace) -> None:
    question = " ".join(args.prompt)
    if args.raw:
        from lucy.llm.client import ask

        print(ask(question).text)
        return
    _stream(build_chat_chain(get_chat_model()), {"input": question})


def cmd_summarize(args: argparse.Namespace) -> None:
    result = build_summarize_chain(get_chat_model()).invoke({"text": _read_text(args)})
    _print_structured(result, args.json)


def cmd_todo(args: argparse.Namespace) -> None:
    result = build_todo_chain(get_chat_model()).invoke({"text": _read_text(args)})
    _print_structured(result, args.json)


def cmd_agent(args: argparse.Namespace) -> None:
    from lucy.agents import manual, prebuilt
    from lucy.tools import ALL_TOOLS

    run = manual.run_agent if args.engine == "manual" else prebuilt.run_agent
    model = get_chat_model()

    def turn(question: str, history: list[BaseMessage]) -> str:
        result = run(model, ALL_TOOLS, question, history=history[-MAX_HISTORY:])
        if args.verbose:
            print(result.format_trace(), file=sys.stderr)
        print(result.answer)
        return result.answer

    if args.prompt:
        turn(" ".join(args.prompt), [])
        return

    history: list[BaseMessage] = []
    print(f"Lucy agent ({get_settings().model}, {args.engine} loop). /reset, /exit.\n")
    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return
        if user == "/reset":
            history.clear()
            print("(history cleared)\n")
            continue
        print("lucy > ", end="", flush=True)
        answer = turn(user, history)
        print()
        # Keep only the question and final answer; tool chatter would fill the context.
        history += [HumanMessage(user), AIMessage(answer)]


def cmd_assistant(args: argparse.Namespace) -> None:
    from lucy.agents.assistant import ask, build_assistant
    from lucy.knowledge.index import open_knowledge
    from lucy.knowledge.tool import make_knowledge_tool
    from lucy.memory import long_term
    from lucy.memory.storage import open_memory
    from lucy.tools import ALL_TOOLS

    settings = get_settings()
    with open_memory(settings) as memory, open_knowledge(settings) as kb:
        tools = [*ALL_TOOLS, make_knowledge_tool(kb)]
        agent = build_assistant(get_chat_model(), tools, memory, settings, kb=kb)
        thread = args.thread

        def turn(question: str) -> None:
            result = ask(agent, question, thread_id=thread, user_id=settings.user_id)
            if args.verbose:
                print(result.format_trace(), file=sys.stderr)
            print(result.answer)

        if args.prompt:
            turn(" ".join(args.prompt))
            return

        print(
            f"Lucy ({settings.model}) · thread '{thread}'\n"
            "Commands: /new, /thread NAME, /memory, /exit\n"
        )
        while True:
            try:
                user = input(f"[{thread}] you > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not user:
                continue
            if user in ("/exit", "/quit"):
                return
            if user == "/new":
                thread = f"chat-{len(list_threads_safe(memory)) + 1}"
                print(f"(new thread '{thread}')\n")
                continue
            if user.startswith("/thread "):
                thread = user.split(maxsplit=1)[1]
                print(f"(switched to thread '{thread}')\n")
                continue
            if user == "/memory":
                facts = long_term.list_facts(memory.store, settings.user_id)
                print(long_term.format_facts(facts), "\n")
                continue
            print("lucy > ", end="", flush=True)
            turn(user)
            print()


def list_threads_safe(memory) -> list[str]:
    from lucy.memory.storage import list_threads

    return list_threads(memory.checkpointer)


def cmd_memory(args: argparse.Namespace) -> None:
    from lucy.memory import long_term
    from lucy.memory.storage import open_memory

    settings = get_settings()
    with open_memory(settings) as memory:
        store, uid = memory.store, settings.user_id
        if args.action == "list":
            print(long_term.format_facts(long_term.list_facts(store, uid)))
        elif args.action == "add":
            text = " ".join(args.value)
            if reason := long_term.check_fact(text):
                raise SystemExit(f"Not saved: {reason}.")
            print(f"Saved [{long_term.add_fact(store, uid, text).id}]")
        elif args.action == "forget":
            ok = long_term.delete_fact(store, uid, " ".join(args.value))
            print("Forgotten." if ok else "No memory with that id.")
        elif args.action == "clear":
            print(f"Deleted {long_term.clear_facts(store, uid)} memories.")


def cmd_threads(args: argparse.Namespace) -> None:
    from lucy.memory.storage import list_threads, open_memory

    with open_memory() as memory:
        if args.action == "list":
            print("\n".join(list_threads(memory.checkpointer)) or "(no threads yet)")
        elif args.action == "show":
            from lucy.agents.assistant import build_assistant, thread_messages

            agent = build_assistant(get_chat_model(), [], memory)
            for m in thread_messages(agent, args.name):
                if m.type in ("human", "ai") and m.content:
                    print(f"{'you ' if m.type == 'human' else 'lucy'} > {m.content}\n")
        elif args.action == "delete":
            memory.checkpointer.delete_thread(args.name)
            print(f"Deleted thread '{args.name}'.")


def cmd_kb(args: argparse.Namespace) -> None:
    from lucy.knowledge.chunking import cite
    from lucy.knowledge.index import open_knowledge

    with open_knowledge() as kb:
        if args.action == "ingest":
            if not args.value:
                raise SystemExit("Give a file or folder: lucy kb ingest PATH")
            path = Path(" ".join(args.value))
            if not path.exists():
                raise SystemExit(f"Not found: {path}")
            print(f"Ingesting {path} ...")
            r = kb.ingest(path)
            for label, items in [
                ("added", r.added),
                ("updated", r.updated),
                ("removed", r.removed),
            ]:
                for s in items:
                    print(f"  {label:8} {s}")
            print(
                f"{len(r.added)} added, {len(r.updated)} updated, {len(r.removed)} removed, "
                f"{len(r.unchanged)} unchanged · {r.chunks} new chunks"
            )
        elif args.action == "search":
            query = " ".join(args.value)
            hits = kb.search(query)
            if not hits:
                print("No relevant chunks (below LUCY_MIN_SCORE and no keyword match).")
            for n, h in enumerate(hits, 1):
                sim = f"{h.similarity:.3f}" if h.similarity is not None else "  -  "
                kw = f"{h.keyword:.2f}" if h.keyword is not None else " - "
                text = " ".join(h.document.page_content.split())[:160]
                print(f"{n}. sim={sim} bm25={kw}  {cite(h.document.metadata)}\n   {text}\n")
        elif args.action == "stats":
            s = kb.stats()
            print(f"{s['files']} files, {s['chunks']} chunks")
            for source in sorted(kb.indexed_files()):
                print(f"  {source}")
        elif args.action == "clear":
            kb.clear()
            print("Knowledge base cleared.")


# ---------- entry point ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lucy", description="Lucy, your personal assistant.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("chat", help="interactive chat").set_defaults(func=cmd_chat)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("prompt", nargs="+")
    p.add_argument("--raw", action="store_true", help="Phase 0 raw call, no LangChain")
    p.set_defaults(func=cmd_ask)

    for name, func, help_text in [
        ("summarize", cmd_summarize, "summarise text"),
        ("todo", cmd_todo, "turn notes into a to-do list"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("text", nargs="*")
        p.add_argument("-f", "--file", help="read text from a file")
        p.add_argument("--json", action="store_true", help="print raw JSON")
        p.set_defaults(func=func)

    p = sub.add_parser("agent", help="agent with tools (calculator, time, weather, search)")
    p.add_argument("prompt", nargs="*", help="leave empty for interactive mode")
    p.add_argument(
        "--engine",
        choices=["manual", "prebuilt"],
        default="manual",
        help="manual = hand-written loop, prebuilt = LangChain create_agent",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="show tool calls and usage")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("assistant", help="Lucy with tools and memory (main command)")
    p.add_argument("prompt", nargs="*", help="leave empty for interactive mode")
    p.add_argument("-t", "--thread", default="main", help="conversation name (default: main)")
    p.add_argument("-v", "--verbose", action="store_true", help="show tool calls and usage")
    p.set_defaults(func=cmd_assistant)

    p = sub.add_parser("memory", help="see or edit what Lucy remembers about you")
    p.add_argument("action", choices=["list", "add", "forget", "clear"])
    p.add_argument("value", nargs="*", help="fact text (add) or id (forget)")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("threads", help="list, show or delete saved conversations")
    p.add_argument("action", choices=["list", "show", "delete"])
    p.add_argument("name", nargs="?", default="main")
    p.set_defaults(func=cmd_threads)

    p = sub.add_parser("kb", help="knowledge base: ingest, search, stats, clear")
    p.add_argument("action", choices=["ingest", "search", "stats", "clear"])
    p.add_argument("value", nargs="*", help="path (ingest) or query (search)")
    p.set_defaults(func=cmd_kb)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page; LLM output often has Unicode.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)
    func: Callable[[argparse.Namespace], None] = args.func
    model = get_settings().model
    try:
        func(args)
    except ConnectionError:
        print(
            f"Lucy is offline: cannot reach Ollama at {get_settings().ollama_host}. "
            "Start it with `ollama serve`.",
            file=sys.stderr,
        )
        return 1
    except ollama.ResponseError as e:
        if e.status_code == 404:
            print(
                f"Ollama: {e.error}. Install it with `ollama pull <model>` "
                f"(chat model: {model}, embedding model: {get_settings().embed_model}).",
                file=sys.stderr,
            )
        else:
            print(f"Ollama error {e.status_code}: {e.error}", file=sys.stderr)
        return 1
    except KnowledgeBaseBusyError as e:
        print(e, file=sys.stderr)
        return 1
    except (OutputParserException, ValueError) as e:
        # Small models sometimes return JSON that does not match the schema.
        print(
            f"The model gave an answer in the wrong format. Try again, or use a larger "
            f"model (LUCY_MODEL=qwen2.5:7b).\nDetails: {e}",
            file=sys.stderr,
        )
        return 1
    except TimeoutError:
        print(
            "The model took too long. Raise LUCY_TIMEOUT or use a smaller model.", file=sys.stderr
        )
        return 1
    return 0
