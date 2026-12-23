"""The HTTP interface. It only translates: the rules are in service.py.

    POST /login                       name + password -> token
    POST /threads/{name}/messages     {"text", "stream"}
    POST /threads/{name}/approval     {"id", "decision", "feedback", "stream"}
    GET  /threads, /threads/{name}    DELETE /threads/{name}
    GET  /tasks, /memories, /usage    DELETE /memories/{id}
    PUT  /notes/{file}                DELETE /notes/{file}   -> a background job
    GET  /jobs/{id}
    GET  /health/live, /health/ready

With "stream": true the reply is a stream of events: step, then answer, approval or error.
Lucy does not stream single words: the guards of Phase 8 check the WHOLE answer first, and a
false "it is booked" that was on the screen cannot be taken back.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, Path, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field, model_validator
from sse_starlette import EventSourceResponse

from lucy.api.logs import request_id
from lucy.api.service import Problem, Run, Service, notes_folder
from lucy.config import Settings
from lucy.knowledge.loaders import SUPPORTED
from lucy.memory import long_term

log = logging.getLogger("lucy.http")

MAX_FILE = 5 * 1024 * 1024
_FILE = re.compile(r"^\w[\w .\-]{0,100}$")

Thread = Annotated[str, Path(pattern=r"^[A-Za-z0-9_\-]{1,60}$")]
Key = Annotated[str | None, Header(alias="Idempotency-Key", max_length=100)]


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    stream: bool = False


class Decision(BaseModel):
    id: str  # from the approval that the user saw
    decision: Literal["approve", "reject", "revise"]
    feedback: str | None = Field(default=None, max_length=1000)
    stream: bool = False

    @model_validator(mode="after")
    def _check(self):
        if (self.decision == "revise") != bool(self.feedback):
            raise ValueError("`feedback` belongs to `revise`, and only to it")
        return self


def create_app(settings: Settings, **service_options) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = await run_in_threadpool(Service, settings, **service_options)
        yield
        await run_in_threadpool(app.state.service.close)

    app = FastAPI(title="Lucy", lifespan=lifespan)
    bearer = OAuth2PasswordBearer(tokenUrl="login")

    def service(request: Request) -> Service:
        return request.app.state.service

    Lucy = Annotated[Service, Depends(service)]

    def user(lucy: Lucy, token: Annotated[str, Depends(bearer)]) -> str:
        if name := lucy.users.from_token(token, settings):
            return name
        raise Problem(401, "not_logged_in", "Log in again.")

    User = Annotated[str, Depends(user)]

    # ---------- every request ----------

    @app.middleware("http")
    async def record(request: Request, call_next):
        number = uuid.uuid4().hex[:12]
        token, start = request_id.set(number), time.perf_counter()
        status = 500
        try:
            try:
                response = await call_next(request)
            except Exception as e:  # noqa: BLE001 - for example, the database is down
                # The details go to the log, not to the user.
                log.error("request failed", exc_info=e)
                body = {"error": "internal", "message": "Something went wrong."}
                response = JSONResponse(body, 500)
            status = response.status_code
            response.headers["X-Request-ID"] = number
            return response
        finally:
            if not request.url.path.startswith("/health"):
                route = request.scope.get("route")
                log.info(
                    "request",
                    extra={
                        "method": request.method,
                        # The pattern, not the path: names of files can be private.
                        "path": getattr(route, "path", "(unknown)"),
                        "status": status,
                        "ms": round(1000 * (time.perf_counter() - start)),
                    },
                )
            request_id.reset(token)

    @app.exception_handler(Problem)
    async def problem(request: Request, e: Problem):
        headers = {"Retry-After": str(e.wait)} if e.wait else {}
        if e.status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse(e.body(), e.status, headers)

    # ---------- login ----------

    @app.post("/login")
    def login(lucy: Lucy, request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()]):
        address = request.client.host if request.client else "?"
        for key, limit in ((f"login:{address}", 30), (f"login:{address}:{form.username}", 8)):
            if wait := lucy.limits.hit(key, limit, 300):
                raise Problem(429, "too_many_requests", "Too many tries. Wait a little.", wait)
        if not lucy.users.login(form.username, form.password):
            log.warning("login refused")
            raise Problem(401, "wrong_login", "Wrong name or password.")
        return {
            "access_token": lucy.users.token(form.username, settings),
            "token_type": "bearer",
            "expires_in": settings.token_minutes * 60,
        }

    # ---------- talking to Lucy ----------

    async def answer(lucy: Service, run: Run, stream: bool):
        await run_in_threadpool(lucy.begin, run)
        loop, events = asyncio.get_running_loop(), asyncio.Queue()
        number = request_id.get()

        def work() -> dict:
            request_id.set(number)  # the run thread writes logs for this request
            reply = lucy.work(run, lambda name: send_event("step", {"name": name}))
            kind = "error" if "error" in reply else "approval" if reply["approval"] else "answer"
            send_event(kind, {k: v for k, v in reply.items() if k != "status"})
            return reply

        def send_event(kind: str, data: dict) -> None:
            if stream:
                loop.call_soon_threadsafe(events.put_nowait, (kind, data))

        # The run has its own thread. If the client goes away, it still finishes, and the
        # answer is in the conversation.
        future = asyncio.wrap_future(lucy.pool.submit(work))
        if not stream:
            reply = await asyncio.shield(future)
            status = reply.get("status", 200)
            headers = {"Retry-After": "30"} if status == 503 else {}
            return JSONResponse({k: v for k, v in reply.items() if k != "status"}, status, headers)

        async def body():
            while True:
                kind, data = await events.get()
                yield {"event": kind, "data": json.dumps(data, ensure_ascii=False)}
                if kind != "step":
                    return

        return EventSourceResponse(body(), ping=15)

    @app.post("/threads/{thread}/messages")
    async def message(lucy: Lucy, who: User, thread: Thread, body: Message, key: Key = None):
        run = Run(who, thread, {"text": body.text.strip()}, key)
        return await answer(lucy, run, body.stream)

    @app.post("/threads/{thread}/approval")
    async def approval(lucy: Lucy, who: User, thread: Thread, body: Decision, key: Key = None):
        run = Run(who, thread, body.model_dump(exclude={"stream"}, exclude_none=True), key)
        return await answer(lucy, run, body.stream)

    @app.get("/threads")
    def threads(lucy: Lucy, who: User):
        return lucy.threads(who)

    @app.get("/threads/{thread}")
    def read_thread(lucy: Lucy, who: User, thread: Thread):
        return lucy.read_thread(who, thread)

    @app.delete("/threads/{thread}", status_code=204)
    def delete_thread(lucy: Lucy, who: User, thread: Thread) -> None:
        lucy.delete_thread(who, thread)

    # ---------- the user's data ----------

    @app.get("/tasks")
    def tasks(lucy: Lucy, who: User, done: bool = False):
        with lucy.lucys.use(who) as mine:
            found = mine.tasks.list_tasks(include_done=done)
            today = date.today()
            due = {t.id for t in mine.tasks.reminders_due(today)}
        return [vars(t) | {"remind_now": t.id in due} for t in found]

    @app.get("/memories")
    def memories(lucy: Lucy, who: User):
        with lucy.lucys.use(who) as mine:
            return [vars(f) for f in long_term.list_facts(mine.memory.store, who)]

    @app.delete("/memories/{fact}", status_code=204)
    def forget(lucy: Lucy, who: User, fact: str) -> None:
        with lucy.lucys.use(who) as mine:
            if not long_term.delete_fact(mine.memory.store, who, fact):
                raise Problem(404, "not_found", "There is no memory with this id.")

    @app.get("/usage")
    def usage(lucy: Lucy, who: User):
        return lucy.usage(who)

    # ---------- notes: saved now, indexed in the background ----------

    def note_path(who: str, file: str):
        name = file if _FILE.match(file) else ""
        suffix = "." + name.rpartition(".")[2].lower()
        if suffix not in SUPPORTED:
            kinds = ", ".join(sorted(SUPPORTED))
            raise Problem(422, "bad_file", f"Use a simple file name that ends in {kinds}.")
        return notes_folder(settings, who) / name

    @app.put("/notes/{file}", status_code=202)
    def add_note(lucy: Lucy, who: User, file: str, content: UploadFile):
        path = note_path(who, file)
        data = content.file.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise Problem(413, "too_big", "A file may be 5 MB at most.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside it, then swap: the worker never reads half a file.
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
        part.write_bytes(data)
        part.replace(path)
        return {"job": lucy.jobs.add(who, "ingest")}

    @app.delete("/notes/{file}", status_code=202)
    def delete_note(lucy: Lucy, who: User, file: str):
        path = note_path(who, file)
        if not path.exists():
            raise Problem(404, "not_found", "There is no such note.")
        path.unlink()
        return {"job": lucy.jobs.add(who, "ingest")}

    @app.get("/jobs/{job}")
    def job(lucy: Lucy, who: User, job: str):
        if found := lucy.jobs.get(job, who):
            return {"status": found.status, "tries": found.tries, "result": found.result}
        raise Problem(404, "not_found", "There is no such job.")

    # ---------- health ----------

    @app.get("/health/live")
    async def live():
        return {"ok": True}

    @app.get("/health/ready")
    def ready(lucy: Lucy):
        """Without the model, Lucy still shows tasks and conversations: that is "ready"."""
        parts = lucy.health()
        return JSONResponse(parts, 200 if parts["database"] and parts["limits"] else 503)

    return app
