"""Phase 9: the HTTP service, with a fake model behind it."""

import json
import logging
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from test_graph import CREATE, TODAY, FakeStructured, go, plan, worker

from lucy.api.app import create_app
from lucy.api.logs import JsonFormatter
from lucy.api.service import settings_for
from lucy.graph.build import build_graph
from lucy.graph.planner import TaskPlan
from lucy.graph.tasks_flow import build_tasks_flow
from lucy.llm.resilient import ModelOfflineError
from lucy.memory import long_term
from lucy.memory.storage import open_memory
from lucy.tasks.store import open_tasks

PASSWORD = "correct horse"


class FakeKb:
    """Reads the folder, so a test can see what the job got."""

    def ingest(self, folder):
        files = sorted(p.name for p in folder.iterdir())
        return SimpleNamespace(added=files, updated=[], removed=[])


class Server:  # also used by test_briefing.py
    def __init__(self, settings):
        self.settings = settings
        self.fake = FakeStructured()
        self.chat = lambda: "chat answer"
        self.opened, self.closed, self.asked = [], [], []
        self.app = create_app(settings, opener=self.opener)
        self.logins = {}

    def script(self, *steps, plans=()):
        """The next plans of the supervisor and of the task planner."""
        from lucy.graph.supervisor import Plan

        self.fake.answers[Plan] += steps
        self.fake.answers[TaskPlan] = list(plans)

    @contextmanager
    def opener(self, settings, shared=None):
        def chat(state):
            self.asked.append(str(state["messages"][-1].content))
            return {"messages": [*state["messages"], AIMessage(self.chat())]}

        self.opened.append(settings.user_id)
        with (
            nullcontext(shared.memory) if shared else open_memory(settings) as memory,
            open_tasks(settings, shared.db if shared else None) as tasks,
        ):
            flow = build_tasks_flow(
                self.fake.with_structured_output(TaskPlan), tasks, lambda: TODAY
            )
            others = {n: worker(n) for n in ("research", "notes", "apps")}
            graph = build_graph(
                None,
                structured_model=self.fake,
                memory=memory,
                tasks=tasks,
                specialists={"chat": RunnableLambda(chat), "tasks": flow, **others},
                today=lambda: TODAY,
                settings=settings,
            )
            traces = SimpleNamespace(delete_thread=lambda name: None)
            yield SimpleNamespace(
                graph=graph, memory=memory, tasks=tasks, apps=[], kb=FakeKb(), traces=traces
            )
        self.closed.append(settings.user_id)

    @property
    def service(self):
        return self.app.state.service

    def headers(self, user):
        if user not in self.logins:
            if user not in self.service.users.names():
                self.service.users.add(user, PASSWORD)
            r = self.client.post("/login", data={"username": user, "password": PASSWORD})
            self.logins[user] = {"Authorization": f"Bearer {r.json()['access_token']}"}
        return self.logins[user]

    def call(self, method, path, user="ana", headers=None, **options):
        return self.client.request(
            method, path, headers=self.headers(user) | (headers or {}), **options
        )

    def say(self, text, thread="main", **options):
        body = {"text": text, "stream": options.pop("stream", False)}
        return self.call("POST", f"/threads/{thread}/messages", json=body, **options)

    def decide(self, approval, decision, thread="main", **options):
        body = {"id": approval["id"], "decision": decision} | options.pop("more", {})
        return self.call("POST", f"/threads/{thread}/approval", json=body, **options)


@pytest.fixture
def server(service_settings):
    server = Server(service_settings)
    with TestClient(server.app, raise_server_exceptions=False) as client:
        server.client = client
        yield server


# ---------- login ----------


def test_everything_needs_a_login(server):
    open_paths = {"/login", "/session", "/health/live", "/health/ready"}
    tried = 0
    for path, methods in server.app.openapi()["paths"].items():
        for method in methods:
            if path not in open_paths:
                tried += 1
                url = path.replace("{", "").replace("}", "")
                assert server.client.request(method, url).status_code == 401, path
    assert tried >= 12
    r = server.client.get("/tasks", headers={"Authorization": "Bearer nonsense"})
    assert r.status_code == 401


def test_wrong_logins_are_limited(server):
    server.headers("ana")
    form = {"username": "ana", "password": "wrong"}
    codes = [server.client.post("/login", data=form).status_code for _ in range(9)]
    assert codes[0] == 401 and codes[-1] == 429
    r = server.client.post("/login", data=form | {"password": PASSWORD})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0


def test_browser_login(server):
    server.headers("ana")
    r = server.client.post("/session", data={"username": "ana", "password": PASSWORD})
    cookie = r.headers["set-cookie"].lower()
    assert r.status_code == 204 and "httponly" in cookie and "samesite=strict" in cookie
    assert "max-age=604800" in cookie  # 7 days
    ours = {"X-Lucy-Web": "1"}
    assert server.client.get("/tasks", headers=ours).status_code == 200
    assert server.client.get("/tasks").status_code == 401  # a request made by another site
    server.client.delete("/session")
    assert server.client.get("/tasks", headers=ours).status_code == 401


def test_page_runs_only_our_scripts(server):
    r = server.client.get("/")
    assert "script-src 'self'" in r.headers["Content-Security-Policy"]
    assert "<script>" not in r.text and "style=" not in r.text  # the policy would block them
    script = server.client.get("/web/app.js").text
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script


# ---------- messages ----------


def test_message_and_history(server):
    server.script(go("chat"))
    r = server.say("hello")
    assert r.status_code == 200 and r.json()["answer"] == "chat answer"
    [thread] = server.call("GET", "/threads").json()
    assert (thread["name"], thread["title"]) == ("main", "hello")
    assert server.call("GET", "/threads/main").json()["messages"] == [
        {"from": "user", "text": "hello"},
        {"from": "lucy", "text": "chat answer"},
    ]
    assert server.call("GET", "/usage").json()["runs"] == 1


def test_users_do_not_see_each_other(server):
    server.script(go("chat"))
    server.say("ana's secret")
    with server.service.lucys.use("ana") as lucy:
        fact = long_term.add_fact(lucy.memory.store, "ana", "Likes tea")
    assert server.call("GET", "/threads/main", user="ben").json()["messages"] == []
    assert server.call("GET", "/threads", user="ben").json() == []
    assert server.call("GET", "/memories", user="ben").json() == []
    assert server.call("DELETE", f"/memories/{fact.id}", user="ben").status_code == 404
    assert server.call("DELETE", f"/memories/{fact.id}").status_code == 204


def test_stream(server):
    server.script(go("chat"))
    r = server.say("hello", stream=True)
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [line.split(": ", 1) for line in r.text.splitlines() if ": " in line]
    events = [value for name, value in lines if name == "event"]
    data = [json.loads(value) for name, value in lines if name == "data"]
    assert events == ["step", "step", "step", "answer"]
    assert data[0] == {"name": "supervisor"} and data[-1]["answer"] == "chat answer"


def test_same_key_runs_once(server):
    server.script(go("chat"))
    key = {"Idempotency-Key": "k1"}
    first = server.say("hello", headers=key).json()
    again = server.say("hello", headers=key).json()
    assert again == first | {"repeated": True} and len(server.asked) == 1
    assert server.say("other", headers=key).status_code == 422


def test_bad_input(server):
    assert server.say("  ").status_code == 422
    assert server.say("x" * 5000).status_code == 422
    assert server.say("x", thread="a:b").status_code == 422  # ":" separates user and thread


# ---------- approvals ----------


def test_approval(server):
    server.script(go("tasks"), plans=[plan(CREATE)])
    r = server.say("add renew road tax").json()
    assert r["answer"] is None and len(r["approval"]["actions"]) == 1
    assert server.call("GET", "/threads/main").json()["approval"] == r["approval"]
    assert server.say("something else").json()["error"] == "approval_needed"
    assert server.call("GET", "/tasks").json() == []

    done = server.decide(r["approval"], "approve")
    assert "Added task" in done.json()["answer"]
    assert [t["title"] for t in server.call("GET", "/tasks").json()] == ["Renew road tax"]
    assert server.decide(r["approval"], "approve").json()["error"] == "no_approval"


def test_old_yes_does_not_approve_a_new_list(server):
    changed = CREATE.model_copy(update={"title": "Something else"})
    server.script(go("tasks"), plans=[plan(CREATE), plan(changed)])
    old = server.say("add renew road tax").json()["approval"]
    new = server.decide(old, "revise", more={"feedback": "other title"}).json()["approval"]
    assert new["id"] != old["id"]
    assert server.decide(old, "approve").json()["error"] == "approval_changed"
    assert server.call("GET", "/tasks").json() == []


# ---------- problems ----------


def test_outage_then_continue(server):
    """The model goes away in the middle. The same message again goes on where it stopped."""

    def offline():
        raise ModelOfflineError

    server.chat = offline
    server.script(go("chat"))
    r = server.say("hello")
    assert r.status_code == 503 and r.json()["error"] == "model_offline"
    assert r.headers["Retry-After"]
    assert server.call("GET", "/tasks").status_code == 200  # the rest still works

    server.chat = lambda: "back again"
    assert server.say("hello").json()["answer"] == "back again"  # no second supervisor plan
    texts = [m["text"] for m in server.call("GET", "/threads/main").json()["messages"]]
    assert texts == ["hello", "back again"]


def test_timeout(server):
    server.settings.run_timeout = 0.05
    server.chat = lambda: time.sleep(0.1) or "late"
    server.script(go("chat"))
    r = server.say("hello")
    assert r.status_code == 504 and r.json()["error"] == "timeout"


def test_unexpected_error_shows_no_details(server):
    def broken():
        raise ValueError("password=123")

    server.chat = broken
    server.script(go("chat"))
    r = server.say("hello", stream=True)
    assert "event: error" in r.text and "123" not in r.text


def test_error_outside_a_run(server, monkeypatch):
    def broken(user):
        raise ValueError("password=123")

    server.headers("ana")
    monkeypatch.setattr(server.service, "threads", broken)
    r = server.call("GET", "/threads")
    assert r.status_code == 500 and r.json()["error"] == "internal" and r.headers["X-Request-ID"]


def test_log_line_is_json_without_the_error_text():
    try:
        raise ValueError("my secret plan")
    except ValueError:
        record = logging.LogRecord("x", 40, "f", 1, "run failed", (), sys.exc_info())
    line = json.loads(JsonFormatter().format(record))
    assert line["error"] == "ValueError" and "secret plan" not in str(line["error"])
    assert line["event"] == "run failed" and "test_api.py" in line["trace"]


def test_limits(server):
    server.headers("ana")
    server.settings.requests_per_minute = 1
    server.script(go("chat"))
    assert server.say("one").status_code == 200
    r = server.say("two")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    server.settings.tokens_per_day = 1
    server.settings.requests_per_minute = 9
    server.service.db.execute("UPDATE usage SET tokens_in = 5")
    assert server.say("three").json()["error"] == "daily_limit"


def test_one_message_at_a_time_and_a_short_queue(server):
    server.settings.max_runs = 1  # room for 4; the pool itself has 2 threads
    started, go_on = threading.Event(), threading.Event()

    def slow():
        started.set()
        go_on.wait(10)
        return "done"

    server.chat = slow
    server.headers("ana")
    server.script(*[go("chat")] * 4)
    results = {}

    def say(thread):
        results[thread] = server.say("hello", thread=thread)

    threads = [threading.Thread(target=say, args=(f"t{i}",)) for i in range(4)]
    threads[0].start()
    started.wait(10)
    assert server.say("hello", thread="t0").json()["error"] == "thread_busy"
    for t in threads[1:]:
        t.start()
    deadline = time.monotonic() + 10
    while server.service.waiting < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.say("hello", thread="t9").json()["error"] == "busy"
    go_on.set()
    for t in threads:
        t.join()
    assert [r.status_code for r in results.values()] == [200] * 4
    assert server.service.waiting == 0


def test_least_used_lucy_is_closed(server):
    for user in ("ana", "ben", "ana", "cat"):  # max_open_users = 2
        server.call("GET", "/tasks", user=user)
    assert server.opened == ["ana", "ben", "cat"] and server.closed == ["ben"]


def test_only_the_owner_uses_mcp_json(service_settings):
    assert settings_for(service_settings, "owner") is service_settings
    ana = settings_for(service_settings, "ana")
    assert ana.mcp_config != service_settings.mcp_config
    assert ana.data_dir.name == "ana" and ana.user_id == "ana"


# ---------- notes and jobs ----------


def wait_for(server, job):
    for _ in range(100):
        found = server.call("GET", f"/jobs/{job}").json()
        if found["status"] == "done":
            return found["result"]
        time.sleep(0.05)
    raise AssertionError(found)


def test_notes_are_indexed_in_the_background(server):
    r = server.call("PUT", "/notes/trip.md", files={"content": b"# Trip"})
    assert r.status_code == 202
    assert wait_for(server, r.json()["job"]) == "1 added, 0 updated, 0 removed"
    assert server.call("GET", f"/jobs/{r.json()['job']}", user="ben").status_code == 404
    assert server.call("GET", "/notes").json() == ["trip.md"]
    assert server.call("GET", "/notes", user="ben").json() == []
    assert server.call("DELETE", "/notes/trip.md", user="ben").status_code == 404
    gone = server.call("DELETE", "/notes/trip.md").json()["job"]
    assert wait_for(server, gone) == "0 added, 0 updated, 0 removed"


@pytest.mark.parametrize("name", ["..%5Cx.md", "a%2Fb.md", "x.exe", ".md", "c:x.md"])
def test_bad_file_names(server, name):
    r = server.call("PUT", f"/notes/{name}", files={"content": b"x"})
    assert r.status_code in (404, 405, 422)


def test_big_file(server, monkeypatch):
    monkeypatch.setattr("lucy.api.app.MAX_FILE", 10)
    r = server.call("PUT", "/notes/a.md", files={"content": b"x" * 11})
    assert r.status_code == 413


def test_tick_a_task(server):
    server.script(go("tasks"), plans=[plan(CREATE)])
    server.decide(server.say("add renew road tax").json()["approval"], "approve")
    [task] = server.call("GET", "/tasks").json()
    done = f"/tasks/{task['id']}/done"
    server.call("POST", done, user="ben")  # with SQLite, ben has his own numbers
    assert len(server.call("GET", "/tasks").json()) == 1
    assert server.call("POST", done).status_code == 204
    assert server.call("GET", "/tasks").json() == []
    assert server.call("GET", "/tasks?done=true").json()[0]["status"] == "done"
    assert server.call("POST", "/tasks/999/done").status_code == 404


def test_activity_and_big_bodies(server):
    server.script(go("tasks"), plans=[plan(CREATE)])
    server.decide(server.say("add renew road tax").json()["approval"], "approve")
    [line] = server.call("GET", "/activity").json()
    assert line["action"].startswith("Create task") and line["result"] == "done"
    assert server.call("GET", "/activity", user="ben").json() == []
    # Before the login, so without one:
    big = {"Content-Length": str(50_000_000)}
    assert server.client.put("/notes/a.md", content=b"x", headers=big).status_code == 413
    r = server.client.put("/notes/a.md", content=iter([b"x"]))
    assert r.status_code == 411


def test_delete_user_leaves_nothing_and_nobody_else_is_touched(server):
    from lucy.api.service import delete_user, settings_for
    from lucy.memory import long_term
    from lucy.memory.storage import open_memory

    for user in ("ana", "ben"):
        server.script(go("tasks"), plans=[plan(CREATE)])
        server.decide(server.say(f"add {user}", user=user).json()["approval"], "approve", user=user)
        server.call("PUT", "/notes/a.md", user=user, files={"content": b"hello"})
        with server.service.lucys.use(user) as lucy:
            long_term.add_fact(lucy.memory.store, user, "Likes tea")
    db, settings = server.service.db, server.settings
    server.service.lucys.close()  # the command asks to stop the service first
    with pytest.raises(ValueError):
        delete_user(settings, db, "owner")
    delete_user(settings, db, "ana")
    assert server.client.get("/tasks", headers=server.logins["ana"]).status_code == 401
    assert not settings_for(settings, "ana").data_dir.exists()
    for table in ("threads", "titles", "usage", "jobs", "users"):
        column = "id" if table == "users" else "user_id"
        rows = db.execute(f"SELECT {column} AS u FROM {table}").fetchall()
        assert {r["u"] for r in rows} == {"ben"}, table
    if settings.database_url:
        for table in ("tasks", "audit"):
            rows = db.execute(f"SELECT user_id AS u FROM {table}").fetchall()
            assert {r["u"] for r in rows} == {"ben"}, table
        with open_memory(settings) as memory:
            assert long_term.list_facts(memory.store, "ana") == []
            assert len(long_term.list_facts(memory.store, "ben")) == 1
            state = memory.checkpointer.get({"configurable": {"thread_id": "ana:main"}})
            assert state is None
    assert len(server.call("GET", "/tasks", user="ben").json()) == 1


# ---------- logs and health ----------


def test_logs_have_no_private_text(server, caplog):
    caplog.set_level("INFO")
    server.script(go("chat"))
    r = server.say("my secret plan", thread="private-name")
    server.call("GET", "/health/live")
    ours = [x for x in caplog.records if x.name.startswith("lucy")]
    text = str([vars(x) for x in ours])
    assert "secret plan" not in text and "private-name" not in text and "chat answer" not in text
    paths = [x.path for x in ours if x.message == "request"]
    assert "/threads/{thread}/messages" in paths and "/health/live" not in paths
    assert r.headers["X-Request-ID"]


def test_ready_without_the_model(server, monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError

    monkeypatch.setattr("lucy.api.service.httpx.get", offline)
    r = server.client.get("/health/ready")
    assert r.status_code == 200 and r.json() == {"database": True, "limits": True, "model": False}
