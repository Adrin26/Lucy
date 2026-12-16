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
            print(f"Model '{model}' is not installed. Run `ollama pull {model}`.", file=sys.stderr)
        else:
            print(f"Ollama error {e.status_code}: {e.error}", file=sys.stderr)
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
