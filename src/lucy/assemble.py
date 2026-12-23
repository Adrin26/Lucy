"""Open everything Lucy needs and connect the parts: used by the CLI, evals and service."""

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from lucy.config import get_settings
from lucy.llm.models import get_chat_model


@contextmanager
def open_lucy(settings=None, connect: bool = True, research_tools=None, shared=None):
    """`connect=False` skips the app connections, for commands that only read saved data.
    The evals replace the `research_tools`, so that the weather is the same in every run.
    `shared` (memory, db, traces): the service opens these once for all users."""
    from lucy.graph.build import build_graph
    from lucy.knowledge.index import open_knowledge
    from lucy.knowledge.tool import make_knowledge_tool
    from lucy.mcp.client import open_apps
    from lucy.memory.storage import open_memory
    from lucy.tasks.store import open_tasks
    from lucy.tools import ALL_TOOLS
    from lucy.tracing import open_traces

    settings = settings or get_settings()
    with (
        nullcontext(shared.traces) if shared else open_traces(settings) as traces,
        nullcontext(shared.memory) if shared else open_memory(settings) as memory,
        open_knowledge(settings) as kb,
        open_tasks(settings, shared.db if shared else None) as tasks,
        open_apps(settings, None if connect else {}) as apps,
    ):
        for app in apps:
            if app.changed:
                print(
                    f"(App '{app.name}' changed these tools, so they are off: "
                    f"{', '.join(app.changed)}. See `lucy apps`.)",
                    file=sys.stderr,
                )
            if app.error:
                print(f"(App '{app.name}' is not connected: {app.error})", file=sys.stderr)
        graph = build_graph(
            get_chat_model(settings),
            structured_model=get_chat_model(settings.model_copy(update={"temperature": 0})),
            memory=memory,
            tasks=tasks,
            tools=ALL_TOOLS if research_tools is None else research_tools,
            kb=kb,
            kb_tool=make_knowledge_tool(kb),
            apps=apps,
            settings=settings,
        )
        if settings.trace:  # every run of this graph reports its steps to the tracer
            graph = graph.with_config(callbacks=[traces.tracer])
        yield SimpleNamespace(
            graph=graph, memory=memory, kb=kb, tasks=tasks, apps=apps, traces=traces
        )
