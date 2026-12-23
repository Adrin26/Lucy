"""Phase 9: storage, limits, jobs and the model's retries. No model needed."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import httpx
import ollama
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama

from lucy.api.limits import Busy, open_limits
from lucy.api.users import UserError, Users
from lucy.calendar.store import CalendarError, CalendarStore
from lucy.config import Settings
from lucy.db import open_db
from lucy.jobs import FIRST_WAIT, LEASE, MAX_TRIES, Jobs, run_one
from lucy.knowledge.index import open_knowledge
from lucy.llm import resilient
from lucy.llm.models import get_chat_model
from lucy.llm.resilient import OPEN_SECONDS, Breaker, ModelOfflineError
from lucy.tasks.store import TaskAction, TaskStore


@pytest.fixture
def db(service_settings):
    with open_db(service_settings) as db:
        yield db


def at_once(count: int, work) -> list:
    """Call `work` from many threads at the same moment."""
    gate = threading.Barrier(count)

    def one(i):
        gate.wait()
        return work(i)

    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(one, range(count)))


# ---------- storage, on SQLite and Postgres ----------


def test_same_operation_at_once_runs_once(db):
    tasks = TaskStore(db, "ana")
    results = at_once(8, lambda i: tasks.apply(TaskAction(kind="create", title="Milk"), "op1"))
    assert len(tasks.list_tasks()) == 1
    assert sum(not r.get("replayed") for r in results) == 1


def test_double_booking_at_once(db):
    now = datetime(2026, 12, 23, 9)

    def book(i):
        try:
            return CalendarStore(db, "ana").book(
                f"Call {i}", now + timedelta(hours=1, minutes=i), 30, "", now
            )
        except CalendarError:
            return None

    CalendarStore(db, "ana")
    assert sum(e is not None for e in at_once(8, book)) == 1
    assert CalendarStore(db, "ben").between(now, now + timedelta(days=1)) == []


def test_failed_transaction_leaves_nothing(db):
    Users(db)
    with pytest.raises(RuntimeError), db.transaction():
        db.execute("INSERT INTO users (id, password, created) VALUES ('x', 'y', 'z')")
        raise RuntimeError
    assert Users(db).names() == []
    assert db.execute("SELECT '100%' AS a WHERE 'a' = ?", ("a",)).fetchone()["a"] == "100%"


# ---------- accounts ----------


def test_users(db, service_settings):
    users = Users(db)
    users.add("ana", "correct horse")
    assert users.login("ana", "correct horse")
    assert not users.login("ana", "wrong horse") and not users.login("nobody", "nobody")
    assert "correct" not in users._get("ana")["password"]
    for name, password in [("ana", "correct horse"), ("../x", "correct horse"), ("bo", "short")]:
        with pytest.raises(UserError):
            users.add(name, password)

    token = users.token("ana", service_settings)
    assert users.from_token(token, service_settings) == "ana"
    head, body, sign = token.split(".")
    assert users.from_token(f"{head}.{body}.{sign[::-1]}", service_settings) is None
    other = service_settings.model_copy(update={"token_minutes": -1})
    assert users.from_token(users.token("ana", other), service_settings) is None  # expired
    users.set_password("ana", "another horse")
    assert users.from_token(token, service_settings) is None  # old logins end


# ---------- limits and locks ----------


def test_limits(service_settings):
    limits = open_limits(service_settings)
    assert [limits.hit("a", 2, 60) for _ in range(2)] == [0, 0]
    assert 0 < limits.hit("a", 2, 60) <= 60
    assert limits.hit("b", 2, 60) == 0
    limits.hit("c", 1, 1)
    time.sleep(1.1)
    assert limits.hit("c", 1, 1) == 0


def test_lock(service_settings):
    limits = open_limits(service_settings)
    with limits.lock("t"):
        with pytest.raises(Busy), limits.lock("t"):
            pass
        with limits.lock("other"):
            pass
    with limits.lock("t"):
        pass


def test_redis_lock_lives_as_long_as_its_owner(service_settings):
    if not service_settings.redis_url:
        pytest.skip("only Redis has leases")
    limits = open_limits(service_settings)
    limits.LEASE = 0.3
    # A long run: the lock is renewed.
    with limits.lock("t"):
        time.sleep(0.8)
        with pytest.raises(Busy), limits.lock("t"):
            pass
    # A killed process: nobody renews it, so it ends.
    limits.redis.set("lucy:lock:t", "dead", px=300)
    with pytest.raises(Busy), limits.lock("t"):
        pass
    time.sleep(0.4)
    old = limits.lock("t")
    old.__enter__()
    limits.redis.set("lucy:lock:t", "new owner", px=5000)
    old.__exit__(None, None, None)  # must not remove the lock of the new owner
    assert limits.redis.get("lucy:lock:t") == b"new owner"


# ---------- jobs ----------


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def test_every_job_is_taken_once(db):
    jobs = Jobs(db)
    ids = {jobs.add("ana", "x", n=n) for n in range(5)}
    taken = [j.id for j in at_once(8, lambda i: jobs.take()) if j]
    assert len(taken) == 5 and set(taken) == ids


def test_job_retries_with_longer_waits_then_fails(db):
    clock = Clock()
    jobs = Jobs(db, clock)
    job = jobs.add("ana", "bad")

    def bad(job):
        raise ValueError("no")

    for n in range(MAX_TRIES):
        assert run_one(jobs, {"bad": bad})
        assert not run_one(jobs, {"bad": bad})  # not yet: it waits
        clock.now += FIRST_WAIT * 2**n
    found = jobs.get(job, "ana")
    assert (found.status, found.tries, found.result) == ("failed", MAX_TRIES, "ValueError: no")
    assert jobs.get(job, "ben") is None


def test_job_of_a_dead_worker_is_taken_again(db):
    clock = Clock()
    jobs = Jobs(db, clock)
    jobs.add("ana", "x")
    dead = jobs.take()
    assert jobs.take() is None
    clock.now += LEASE
    again = jobs.take()
    assert again.id == dead.id
    jobs.fail(dead, "late")  # it was only slow: its result does not count any more
    jobs.finish(again, "ok")
    assert jobs.get(again.id, "ana").result == "ok"


# ---------- the model ----------


@pytest.fixture
def server(monkeypatch):
    """A fake Ollama: model name -> an error or a text. Records who was called."""
    monkeypatch.setattr(resilient, "_breakers", {})
    monkeypatch.setattr(resilient.time, "sleep", lambda s: calls.append(s))
    calls, plan = [], {}

    def generate(self, *args, **kwargs):
        calls.append(self.model)
        answer = plan[self.model]
        answer = answer.pop(0) if isinstance(answer, list) else answer
        if isinstance(answer, Exception):
            raise answer
        return ChatResult(generations=[ChatGeneration(message=AIMessage(answer))])

    monkeypatch.setattr(ChatOllama, "_generate", generate)
    return plan, calls


def model(*fallbacks):
    return get_chat_model(Settings(_env_file=None, model="big", fallback_models=list(fallbacks)))


def test_short_failure_is_retried(server):
    plan, calls = server
    plan["big"] = [ConnectionError(), ollama.ResponseError("loading", 503), "hi"]
    assert model().invoke("x").content == "hi"
    assert calls == ["big", 0.5, "big", 2.0, "big"]


def test_fallback_and_breaker(server):
    plan, calls = server
    plan |= {"big": ConnectionError(), "small": "small answer"}
    lucy = model("small@http://other:11434")
    assert lucy.fallbacks[0].base_url == "http://other:11434"
    for _ in range(3):
        assert lucy.invoke("x").content == "small answer"
    calls.clear()
    lucy.invoke("x")
    assert calls == ["small"]  # the breaker is open: "big" is not even tried


def test_all_models_offline(server):
    plan, calls = server
    plan |= {"big": httpx.ReadTimeout("slow"), "small": ollama.ResponseError("missing", 404)}
    with pytest.raises(ModelOfflineError):
        model("small").invoke("x")
    assert calls == ["big", "small"]  # no second try for a timeout or a missing model


def test_wrong_request_is_not_an_outage(server):
    plan, calls = server
    plan |= {"big": ollama.ResponseError("bad request", 400), "small": "hi"}
    with pytest.raises(ollama.ResponseError):
        model("small").invoke("x")
    assert calls == ["big"]


def test_breaker_lets_one_caller_try_again():
    clock = Clock()
    breaker = Breaker(clock)
    for _ in range(3):
        breaker.record(False)
    assert not breaker.allows()
    clock.now += OPEN_SECONDS
    assert [breaker.allows(), breaker.allows()] == [True, False]
    breaker.record(True)
    assert breaker.allows()


def test_notes_open_without_the_model(service_settings):
    """An outage must not stop a user who only wants to see their tasks."""

    class Offline:
        def embed_query(self, text):
            raise ConnectionError

    with open_knowledge(service_settings, Offline()) as kb:
        assert kb.search("anything") == [] and kb.stats() == {"files": 0, "chunks": 0}
        kb.clear()
