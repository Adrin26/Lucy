"""Connect Lucy to MCP servers and turn their tools into LangChain tools.

Three safety rules, all enforced here in code:
1. Only tools listed in the config are visible to the model. New or renamed tools on a
   server stay hidden until the user lists them.
2. The config, not the server, says which tools write. A server can claim "read only"
   about a tool that deletes things, so its hints are not trusted.
3. Servers get only the environment variables named for them in the config.

MCP is async and Lucy's graph is sync, so the connections live in an event loop on a
background thread, and each tool gets a small sync wrapper.
"""

import asyncio
import os
import re
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import TextIO

from dotenv import dotenv_values
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_mcp_adapters.sessions import create_session
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lucy.config import Settings, get_settings

# Long results push the conversation out of a small model's context window.
MAX_RESULT_CHARS = 6000


class McpConfigError(Exception):
    """mcp.json has a problem the user must fix."""


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo such as "wirte" is an error

    description: str = ""  # tells the router what this app is for
    # Local server: a program Lucy starts...
    command: str | None = None
    args: list[str] = []
    env: dict[str, str] = {}
    # ...or a remote server: a URL.
    url: str | None = None
    headers: dict[str, str] = {}
    # Policy: tool names. Everything not listed is hidden.
    read: list[str] = []
    write: list[str] = []
    enabled: bool = True

    @model_validator(mode="after")
    def _check(self):
        if bool(self.command) == bool(self.url):
            raise ValueError("give either `command` (local) or `url` (remote)")
        if both := set(self.read) & set(self.write):
            raise ValueError(f"listed as both read and write: {sorted(both)}")
        return self


class McpConfig(BaseModel):
    servers: dict[str, ServerConfig] = Field(default_factory=dict, alias="mcpServers")


def builtin_servers(settings: Settings) -> dict[str, ServerConfig]:
    """Lucy's own calendar, reached over MCP like any other app."""
    env = {
        "LUCY_DATA_DIR": str(settings.data_dir.resolve()),
        "LUCY_USER_ID": settings.user_id,
    }
    if settings.database_url:
        env["LUCY_DATABASE_URL"] = settings.database_url.get_secret_value()
    if zone := os.environ.get("TZ"):  # the server must have the same local time
        env["TZ"] = zone
    if fake := os.environ.get("LUCY_FAKE_NOW"):  # evals: the server needs the same clock
        env["LUCY_FAKE_NOW"] = fake
    return {
        "calendar": ServerConfig(
            description="the user's calendar: events, meetings, appointments, free time",
            command=sys.executable,
            args=["-m", "lucy.mcp.server"],
            env=env,
            read=["list_events", "find_free_slots"],
            write=["book_event", "cancel_event"],
        )
    }


def load_config(settings: Settings | None = None) -> dict[str, ServerConfig]:
    """Built-in servers plus mcp.json. An entry with the same name replaces the built-in."""
    settings = settings or get_settings()
    servers = builtin_servers(settings)
    path = settings.mcp_config
    if path.exists():
        try:
            servers |= McpConfig.model_validate_json(path.read_text(encoding="utf-8")).servers
        except ValidationError as e:
            first = e.errors()[0]
            where = ".".join(map(str, first["loc"]))
            raise McpConfigError(f"{path}: {where}: {first['msg']}") from None
    return {name: s for name, s in servers.items() if s.enabled}


def _expand(text: str) -> str:
    """Replace ${NAME} with a value from the environment or .env."""

    def value(match: re.Match) -> str:
        name = match.group(1)
        found = os.environ.get(name) or dotenv_values(".env").get(name)
        if not found:
            raise McpConfigError(f"{name} is not set (put it in .env)")
        return found

    return re.sub(r"\$\{(\w+)\}", value, text)


@asynccontextmanager
async def _session(server: ServerConfig, log: TextIO) -> AsyncIterator[ClientSession]:
    """Open one connection. `${NAME}` is filled in here, so a missing token fails only
    this server."""
    if server.url:
        connection = {
            "transport": "streamable_http",
            "url": _expand(server.url),
            "headers": {k: _expand(v) for k, v in server.headers.items()},
        }
        async with create_session(connection) as session:
            yield session
        return
    params = StdioServerParameters(
        command=server.command,
        args=[_expand(a) for a in server.args],
        # The MCP SDK adds only a short safe list (PATH, TEMP, ...), not our whole env.
        env={k: _expand(v) for k, v in server.env.items()},
    )
    # Servers log to stderr. Keep that in a file, out of the conversation.
    async with (
        stdio_client(params, errlog=log) as (read, write),
        ClientSession(read, write) as session,
    ):
        yield session


@dataclass
class App:
    """One server: what it offers and whether it is connected."""

    name: str
    description: str = ""
    read: list[BaseTool] = field(default_factory=list)
    write: list[BaseTool] = field(default_factory=list)
    hidden: list[str] = field(default_factory=list)  # offered by the server, not in the config
    missing: list[str] = field(default_factory=list)  # in the config, not on the server
    error: str | None = None


def _reason(error: BaseException) -> str:
    """The useful part of an error: async libraries wrap it in groups."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def to_text(content) -> str:
    """MCP results are lists of blocks; the model needs plain text of limited length."""
    if isinstance(content, list):
        content = "\n".join(
            b.get("text", f"[{b.get('type', 'content')} not shown]")
            if isinstance(b, dict)
            else str(b)
            for b in content
        )
    text = str(content)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "\n[cut: the result was too long]"
    return text


class _Loop:
    """An event loop on a background thread."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="mcp", daemon=True)
        self.thread.start()

    def submit(self, coroutine) -> Future:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)


def sync_tool(
    tool: BaseTool, loop: _Loop, timeout: float, writes: bool, app: App | None = None
) -> BaseTool:
    """Wrap an async MCP tool so the sync graph can call it. Failures become text the
    model can read, never exceptions that kill the run."""

    def call(**kwargs) -> str:
        future = loop.submit(tool.ainvoke(kwargs))
        try:
            return to_text(future.result(timeout))
        except Exception as e:  # noqa: BLE001 - any server failure is reported as text
            future.cancel()
            if app and not isinstance(e, ToolException):  # not the tool's own "no": the
                app.error = _reason(e)  # connection is broken, so the service opens a new one
            if writes:
                # The request may have arrived before the connection failed.
                return (
                    f"Error: {_reason(e)}. It is UNKNOWN whether the change was made. "
                    "Do not repeat it. Check with a read tool, or tell the user to check."
                )
            return f"Error: {_reason(e)}"

    return StructuredTool(
        name=tool.name, description=tool.description, args_schema=tool.args_schema, func=call
    )


@contextmanager
def open_apps(
    settings: Settings | None = None, servers: dict[str, ServerConfig] | None = None
) -> Iterator[list[App]]:
    """Connect to every enabled server, and disconnect on exit. A server that fails to
    start is reported in `App.error`; the others still work."""
    settings = settings or get_settings()
    servers = load_config(settings) if servers is None else servers
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    log = (settings.data_dir / "mcp.log").open("w", encoding="utf-8")
    loop = _Loop()
    stop = asyncio.Event()

    async def keep_open(name: str, config: ServerConfig, ready: asyncio.Future) -> None:
        # One task opens AND closes the session: the MCP SDK requires it.
        try:
            async with _session(config, log) as session:
                await session.initialize()
                tools = await load_mcp_tools(session, server_name=name, tool_name_prefix=True)
                if not ready.done():
                    ready.set_result(tools)
                await stop.wait()
        except Exception as e:  # noqa: BLE001
            if not ready.done():
                ready.set_exception(RuntimeError(_reason(e)))

    async def connect(name: str, config: ServerConfig) -> App:
        app = App(name, config.description)
        ready = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(keep_open(name, config, ready))
        tasks.append(task)
        try:
            found = await asyncio.wait_for(ready, settings.mcp_start_timeout)
        except TimeoutError:
            task.cancel()
            app.error = f"did not start within {settings.mcp_start_timeout:.0f}s"
            return app
        except RuntimeError as e:
            app.error = str(e)
            return app
        by_name = {t.name.removeprefix(f"{name}_"): t for t in found}
        for kind, names in (("read", config.read), ("write", config.write)):
            for tool_name in names:
                if tool_name in by_name:
                    wrapped = sync_tool(
                        by_name[tool_name], loop, settings.mcp_call_timeout, kind == "write", app
                    )
                    getattr(app, kind).append(wrapped)
                else:
                    app.missing.append(tool_name)
        app.hidden = sorted(set(by_name) - set(config.read) - set(config.write))
        return app

    async def connect_all() -> list[App]:
        return list(await asyncio.gather(*(connect(n, c) for n, c in servers.items())))

    async def disconnect() -> None:
        stop.set()
        if tasks:
            await asyncio.wait(tasks, timeout=10)

    tasks: list[asyncio.Task] = []
    try:
        yield loop.submit(connect_all()).result()
    finally:
        loop.submit(disconnect()).result()
        loop.close()
        log.close()
