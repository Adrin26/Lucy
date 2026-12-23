"""Command-line entry point.

uv run lucy chat                     # interactive chat (streaming)
uv run lucy ask "question"           # one question (streaming)
uv run lucy ask --raw "question"     # Phase 0: raw Ollama call, no LangChain
uv run lucy summarize "long text"    # structured summary
uv run lucy todo "messy notes"       # structured to-do list
uv run lucy assistant                # main assistant: tools, notes, tasks, apps
uv run lucy apps                     # connected apps (MCP) and their permissions
uv run lucy calendar                 # upcoming events
uv run lucy serve                    # Phase 9: the HTTP service
uv run lucy briefing                 # Phase 10: your day in one page
uv run lucy worker                   # background jobs, for more than one process
uv run lucy users add NAME           # give somebody a login
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import ollama
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel

from lucy.assemble import open_lucy
from lucy.chains import build_chat_chain, build_summarize_chain, build_todo_chain
from lucy.config import get_settings
from lucy.knowledge.index import KnowledgeBaseBusyError
from lucy.llm.models import get_chat_model
from lucy.mcp.client import McpConfigError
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


def _ask_approval(approval: dict) -> dict | None:
    """Show the proposed changes and read the user's decision. None = no answer
    (input closed): the run stays paused and can be answered later."""
    print("\nI'm about to:")
    for line in approval["actions"]:
        print(f"  • {line}")
    try:
        reply = input("Approve? [y]es / [n]o / or type what to change: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if reply.lower() in ("y", "yes", "ok", "approve"):
        return {"decision": "approve"}
    if reply.lower() in ("", "n", "no", "reject", "cancel"):
        return {"decision": "reject"}
    return {"decision": "revise", "feedback": reply}


def _show_turn(turn, verbose: bool) -> None:
    if verbose and turn.nodes:
        tools = f" | tools: {', '.join(turn.tools)}" if turn.tools else ""
        print(f"  [{' → '.join(turn.nodes)}{tools} | {turn.seconds:.1f}s]", file=sys.stderr)
    if turn.answer is not None:
        print(turn.answer)


def _drive(graph, turn, thread: str, user_id: str, verbose: bool) -> None:
    """Keep asking for approval until the turn finishes or the user stops answering."""
    from lucy.graph.run import resume

    _show_turn(turn, verbose)
    while turn.approval:
        decision = _ask_approval(turn.approval)
        if decision is None:
            print(f"(Waiting for your approval. Run `lucy assistant -t {thread}` to answer.)")
            return
        turn = resume(graph, decision, thread_id=thread, user_id=user_id)
        _show_turn(turn, verbose)


def cmd_assistant(args: argparse.Namespace) -> None:
    if args.engine == "agent":  # Phase 3/4 single agent, kept for comparison
        return cmd_assistant_agent(args)

    from datetime import date

    from lucy.graph.run import pending_approval, send
    from lucy.memory import long_term
    from lucy.tasks.store import format_tasks

    settings = get_settings()
    uid = settings.user_id
    with open_lucy(settings) as lucy:
        thread = args.thread

        # A run paused for approval survives restarts: offer it first.
        if pending := pending_approval(lucy.graph, thread):
            print(f"You have a pending approval in thread '{thread}':")
            from lucy.graph.run import Turn

            _drive(lucy.graph, Turn(None, pending), thread, uid, args.verbose)

        if args.prompt:
            text = " ".join(args.prompt)
            turn = send(lucy.graph, text, thread_id=thread, user_id=uid, only=args.only)
            _drive(lucy.graph, turn, thread, uid, args.verbose)
            return

        only = f" · only {args.only}" if args.only else ""
        print(f"Lucy ({settings.model}) · thread '{thread}'{only}")
        if due := lucy.tasks.reminders_due(date.today()):
            print("Reminders:\n" + format_tasks(due))
        print("Commands: /new, /thread NAME, /memory, /tasks, /exit\n")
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
                thread = f"chat-{len(list_threads_safe(lucy.memory)) + 1}"
                print(f"(new thread '{thread}')\n")
                continue
            if user.startswith("/thread "):
                thread = user.split(maxsplit=1)[1]
                print(f"(switched to thread '{thread}')\n")
                continue
            if user == "/memory":
                print(long_term.format_facts(long_term.list_facts(lucy.memory.store, uid)), "\n")
                continue
            if user == "/tasks":
                print(format_tasks(lucy.tasks.list_tasks()), "\n")
                continue
            print("lucy > ", end="", flush=True)
            turn = send(lucy.graph, user, thread_id=thread, user_id=uid, only=args.only)
            _drive(lucy.graph, turn, thread, uid, args.verbose)
            print()


def cmd_assistant_agent(args: argparse.Namespace) -> None:
    from lucy.agents.assistant import ask, build_assistant
    from lucy.knowledge.index import open_knowledge
    from lucy.knowledge.tool import make_knowledge_tool
    from lucy.memory.storage import open_memory
    from lucy.tools import ALL_TOOLS

    settings = get_settings()
    with open_memory(settings) as memory, open_knowledge(settings) as kb:
        tools = [*ALL_TOOLS, make_knowledge_tool(kb)]
        agent = build_assistant(get_chat_model(), tools, memory, settings, kb=kb)
        question = " ".join(args.prompt) or input("you > ")
        result = ask(agent, question, thread_id=args.thread, user_id=settings.user_id)
        if args.verbose:
            print(result.format_trace(), file=sys.stderr)
        print(result.answer)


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
    from lucy.graph.run import history, replay
    from lucy.memory.storage import list_threads

    settings = get_settings()
    # Only a replay can call apps again.
    with open_lucy(settings, connect=args.action == "replay") as lucy:
        if args.action == "list":
            print("\n".join(list_threads(lucy.memory.checkpointer)) or "(no threads yet)")
        elif args.action == "show":
            state = lucy.graph.get_state({"configurable": {"thread_id": args.name}})
            for m in state.values.get("messages", []):
                if m.type in ("human", "ai") and m.content:
                    print(f"{'you ' if m.type == 'human' else 'lucy'} > {m.content}\n")
        elif args.action == "history":
            print(f"{'checkpoint':38} {'step':>4}  {'msgs':>4}  next")
            for r in history(lucy.graph, args.name):
                print(f"{r['checkpoint_id']:38} {r['step']!s:>4}  {r['messages']:>4}  {r['next']}")
        elif args.action == "replay":
            if not args.checkpoint:
                raise SystemExit("Give a checkpoint id: lucy threads replay NAME CHECKPOINT")
            turn = replay(lucy.graph, args.name, args.checkpoint, settings.user_id)
            _drive(lucy.graph, turn, args.name, settings.user_id, verbose=True)
        elif args.action == "delete":
            lucy.memory.checkpointer.delete_thread(args.name)
            lucy.traces.delete_thread(args.name)  # they hold the same text
            print(f"Deleted thread '{args.name}'.")


def cmd_tasks(args: argparse.Namespace) -> None:
    from lucy.tasks.store import format_tasks, open_tasks

    with open_tasks() as tasks:
        print(format_tasks(tasks.list_tasks(include_done=args.all)))


def cmd_audit(args: argparse.Namespace) -> None:
    from datetime import datetime

    from lucy.tasks.store import open_tasks

    with open_tasks() as tasks:
        for line in reversed(tasks.audit.recent()):
            when = datetime.fromisoformat(line["at"]).astimezone()
            print(f"{when:%d %b %H:%M}  {line['action']}\n              -> {line['result']}")


def cmd_graph(args: argparse.Namespace) -> None:
    with open_lucy(connect=False) as lucy:
        # xray=1 also draws the inside of each specialist
        print(lucy.graph.get_graph(xray=args.xray).draw_mermaid())


def cmd_calendar(args: argparse.Namespace) -> None:
    from datetime import datetime, time, timedelta

    from lucy.calendar.store import open_calendar
    from lucy.dates import local_today

    start = datetime.combine(local_today(), time())
    with open_calendar() as cal:
        events = cal.between(start, start + timedelta(days=args.days))
    print("\n".join(map(str, events)) or f"(no events in the next {args.days} days)")


def cmd_apps(args: argparse.Namespace) -> None:
    """Show connected apps and the policy for every tool."""
    from lucy.mcp.client import open_apps

    with open_apps(trust=args.trust) as apps:
        for app in apps:
            print(f"{app.name}: {app.error or 'connected'}")
            for label, names in [
                ("read (runs freely)", [t.name for t in app.read]),
                ("write (asks you first)", [t.name for t in app.write]),
                ("hidden (not in your config)", app.hidden),
                ("in your config, but not on the server", app.missing),
                (f"CHANGED, off until `lucy apps --trust {app.name}`", app.changed),
            ]:
                if names:
                    print(f"  {label}: {', '.join(names)}")
    path = get_settings().mcp_config
    print(f"\nConfig: {path if path.exists() else f'{path} not found, built-in apps only'}")


def cmd_traces(args: argparse.Namespace) -> None:
    from datetime import datetime

    from lucy.tracing import format_tree, open_traces, question, tree

    with open_traces() as traces:
        if args.action == "list":
            for run in traces.runs(args.limit):
                when = datetime.fromtimestamp(run.started)
                seconds = "   ?  " if run.seconds is None else f"{run.seconds:5.1f}s"
                text = " ".join(question(run).split())[:70] or "(answer to an approval)"
                print(f"{run.id[-12:]}  {when:%m-%d %H:%M}  {seconds}  {run.status:7}  {text}")
        elif args.action == "show":
            # Without an id: the newest run.
            trace_id = args.id or next((r.id for r in traces.runs(1)), "")
            root = tree(traces.spans(trace_id))
            if root is None:
                raise SystemExit("No trace with that id. See `lucy traces list`.")
            print(format_tree(root, full=args.full))
        elif args.action == "stats":
            print(
                f"{'step':34} {'count':>5} {'p50':>7} {'p95':>7} {'total':>8} {'errors':>6}"
                f" {'tokens in':>10} {'out':>7}"
            )
            for r in traces.stats():
                print(
                    f"{r['kind'] + ' ' + r['name']:34} {r['count']:>5} {r['p50']:>6.2f}s"
                    f" {r['p95']:>6.2f}s {r['total']:>7.1f}s {r['errors']:>6}"
                    f" {r['tokens_in'] or '-':>10} {r['tokens_out'] or '-':>7}"
                )
        elif args.action == "clear":
            print(f"Deleted {traces.clear()} traces.")


def cmd_mcp_server(args: argparse.Namespace) -> None:
    from lucy.mcp.server import server

    server.run()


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


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from lucy.api.app import create_app
    from lucy.api.logs import setup_logs

    settings = get_settings()
    secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else ""
    if len(secret) < 32:
        raise SystemExit(
            "LUCY_JWT_SECRET needs at least 32 random characters. Make one and put it in .env:\n"
            '  uv run python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    setup_logs()
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        log_config=None,
        timeout_graceful_shutdown=50,  # let the running answers finish
    )


def cmd_worker(args: argparse.Namespace) -> None:
    import signal
    import threading

    from lucy.api.logs import setup_logs
    from lucy.api.service import ingest_alone, job_handlers, ticker
    from lucy.api.users import Users
    from lucy.db import open_db
    from lucy.jobs import Jobs, work

    settings = get_settings()
    if not (settings.database_url and settings.qdrant_url):
        raise SystemExit("Without Postgres and Qdrant, `lucy serve` runs the jobs itself.")
    setup_logs()
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    with open_db(settings, size=2) as db:
        jobs = Jobs(db)
        handlers = job_handlers(settings, db, lambda job: ingest_alone(settings, job.user_id))
        work(jobs, handlers, stop, tick=ticker(settings, db, Users(db), jobs))


def cmd_telegram(args: argparse.Namespace) -> None:
    import signal

    from lucy.api.logs import setup_logs
    from lucy.api.service import Service
    from lucy.telegram import start_bot

    settings = get_settings()
    if not settings.telegram_token:
        raise SystemExit("Put LUCY_TELEGRAM_TOKEN in .env first (from @BotFather).")
    if not settings.database_url:
        raise SystemExit("Without Postgres, `lucy serve` runs the bot itself.")
    setup_logs()
    service = Service(settings)
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: service.stop.set())
    service.bot = start_bot(service)
    while service.bot.is_alive():
        service.bot.join(1)
    service.close()


def cmd_briefing(args: argparse.Namespace) -> None:
    from lucy.briefing import Inbox, write_briefing
    from lucy.db import open_db

    settings = get_settings()
    with open_db(settings) as db:
        preferences = Inbox(db).preferences(settings.user_id)
        print(write_briefing(settings, preferences, get_chat_model(settings), db))


def _delete_user(db, users, name: str) -> None:
    from lucy.api.service import delete_user

    if name not in users.names():
        raise SystemExit(f"There is no user '{name}'.")
    print(f"This deletes the login of {name} and ALL their data. It cannot be undone.")
    print("Stop the service first. Type the name again to go on.")
    if input("Name: ").strip() != name:
        raise SystemExit("Nothing was deleted.")
    try:
        delete_user(get_settings(), db, name)
    except (ValueError, OSError) as e:
        raise SystemExit(f"Not finished: {e}") from None
    print("Deleted.")


def cmd_users(args: argparse.Namespace) -> None:
    from getpass import getpass

    from lucy.api.users import UserError, Users
    from lucy.db import open_db

    with open_db(size=1) as db:
        users = Users(db)
        if args.action == "list":
            print("\n".join(users.names()) or "(no users yet)")
            return
        if not args.name:
            raise SystemExit("Give a name.")
        if args.action == "delete":
            return _delete_user(db, users, args.name)
        password = getpass("Password: ") if sys.stdin.isatty() else sys.stdin.readline().strip()
        if sys.stdin.isatty() and getpass("Again: ") != password:
            raise SystemExit("The passwords are different.")
        try:
            (users.add if args.action == "add" else users.set_password)(args.name, password)
        except UserError as e:
            raise SystemExit(f"Not saved: {e}.") from None
        print("Saved.")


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

    p = sub.add_parser("assistant", help="Lucy: tools, memory, notes, tasks (main command)")
    p.add_argument("prompt", nargs="*", help="leave empty for interactive mode")
    p.add_argument("-t", "--thread", default="main", help="conversation name (default: main)")
    p.add_argument(
        "--engine",
        choices=["graph", "agent"],
        default="graph",
        help="graph = supervisor and specialists (default), agent = Phase 3/4 single agent",
    )
    p.add_argument(
        "--only",
        choices=["chat", "research", "notes", "tasks", "apps"],
        help="skip the supervisor and use one specialist (to test it alone)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="show tool calls and usage")
    p.set_defaults(func=cmd_assistant)

    p = sub.add_parser("memory", help="see or edit what Lucy remembers about you")
    p.add_argument("action", choices=["list", "add", "forget", "clear"])
    p.add_argument("value", nargs="*", help="fact text (add) or id (forget)")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("threads", help="saved conversations: list, show, history, replay, delete")
    p.add_argument("action", choices=["list", "show", "history", "replay", "delete"])
    p.add_argument("name", nargs="?", default="main")
    p.add_argument("checkpoint", nargs="?", help="checkpoint id (replay)")
    p.set_defaults(func=cmd_threads)

    sub.add_parser("audit", help="everything Lucy changed for you").set_defaults(func=cmd_audit)

    p = sub.add_parser("tasks", help="show your task list")
    p.add_argument("--all", action="store_true", help="include completed tasks")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("traces", help="what happened inside each run (saved locally)")
    p.add_argument("action", choices=["list", "show", "stats", "clear"])
    p.add_argument("id", nargs="?", help="trace id for show (default: the newest run)")
    p.add_argument("--full", action="store_true", help="show whole prompts and outputs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_traces)

    p = sub.add_parser("graph", help="print Lucy's graph (Mermaid)")
    p.add_argument("--xray", type=int, default=0, help="1 = also draw inside the specialists")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("calendar", help="show your calendar")
    p.add_argument("--days", type=int, default=14)
    p.set_defaults(func=cmd_calendar)

    p = sub.add_parser("apps", help="connected apps and what each tool may do")
    p.add_argument("--trust", metavar="NAME", help="accept the changed tools of this app")
    p.set_defaults(func=cmd_apps)
    sub.add_parser("mcp-server", help="share Lucy's calendar and tasks over MCP").set_defaults(
        func=cmd_mcp_server
    )

    p = sub.add_parser("serve", help="run Lucy as an HTTP service")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other computers")
    p.add_argument("--port", type=int, default=8400)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("worker", help="run background jobs").set_defaults(func=cmd_worker)

    sub.add_parser("telegram", help="run the Telegram bot").set_defaults(func=cmd_telegram)
    sub.add_parser("briefing", help="your day in one page").set_defaults(func=cmd_briefing)

    p = sub.add_parser("users", help="logins for the service: add, password, list, delete")
    p.add_argument("action", choices=["add", "password", "list", "delete"])
    p.add_argument("name", nargs="?")
    p.set_defaults(func=cmd_users)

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
    except McpConfigError as e:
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
