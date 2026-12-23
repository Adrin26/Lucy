"""Background jobs in a database table: slow work that a request must not wait for.

A job is saved before the request is answered, so it survives a restart. A worker takes a job
for LEASE seconds. If the worker dies, the time runs out and another worker takes the job, so
a job can run twice: every kind of job must be safe to repeat (ingest is: it skips files that
did not change).
"""

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL,
    status TEXT NOT NULL,          -- waiting, running, done or failed
    tries INTEGER NOT NULL DEFAULT 0,
    run_at REAL NOT NULL,          -- waiting: not before; running: the lease ends
    created REAL NOT NULL,
    result TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS jobs_next ON jobs (status, run_at);
"""
LEASE = 600.0
MAX_TRIES = 8
FIRST_WAIT = 5.0  # then 10, 20, 40...: backoff, about 10 minutes in total
KEEP = 7 * 86400  # finished jobs
TICK = 20.0

log = logging.getLogger("lucy.jobs")


@dataclass
class Job:
    id: str
    user_id: str
    kind: str
    data: dict
    status: str
    tries: int
    result: str


class Jobs:
    def __init__(self, db, clock: Callable[[], float] = time.time):
        self.db, self.clock = db, clock
        db.create(SCHEMA)

    def add(self, user_id: str, kind: str, once: str | None = None, **data) -> str:
        """`once`: a name for this job. A second job with the same name is not added."""
        job_id, now = once or uuid.uuid4().hex, self.clock()
        self.db.execute(
            "INSERT INTO jobs (id, user_id, kind, data, status, run_at, created)"
            " VALUES (?, ?, ?, ?, 'waiting', ?, ?) ON CONFLICT (id) DO NOTHING",
            (job_id, user_id, kind, json.dumps(data), now, now),
        )
        return job_id

    def get(self, job_id: str, user_id: str) -> Job | None:
        row = self.db.execute(
            "SELECT * FROM jobs WHERE id = ? AND user_id = ?", (job_id, user_id)
        ).fetchone()
        return self._job(row) if row else None

    @staticmethod
    def _job(row) -> Job:
        names = ("id", "user_id", "kind", "status", "tries", "result")
        return Job(data=json.loads(row["data"]), **{n: row[n] for n in names})

    def take(self) -> Job | None:
        """The next job, now ours. Also one whose worker died (its lease ended)."""
        now = self.clock()
        with self.db.transaction("jobs"):
            row = self.db.execute(
                "SELECT * FROM jobs WHERE status IN ('waiting', 'running') AND run_at <= ?"
                " ORDER BY run_at LIMIT 1",
                (now,),
            ).fetchone()
            if row is None:
                return None
            self.db.execute(
                "UPDATE jobs SET status = 'running', tries = tries + 1, run_at = ? WHERE id = ?",
                (now + LEASE, row["id"]),
            )
        job = self._job(row)
        job.tries += 1
        return job

    def finish(self, job: Job, result: str) -> None:
        self._set(job, "done", self.clock(), result)

    def fail(self, job: Job, error: str) -> None:
        if job.tries >= MAX_TRIES:
            self._set(job, "failed", self.clock(), error)
        else:
            self._set(job, "waiting", self.clock() + FIRST_WAIT * 2 ** (job.tries - 1), error)

    def _set(self, job: Job, status: str, run_at: float, result: str) -> None:
        # Only if it is still ours: after a very slow run, another worker may have it.
        self.db.execute(
            "UPDATE jobs SET status = ?, run_at = ?, result = ?"
            " WHERE id = ? AND status = 'running' AND tries = ?",
            (status, run_at, result[:500], job.id, job.tries),
        )

    def clean(self) -> None:
        self.db.execute(
            "DELETE FROM jobs WHERE status IN ('done', 'failed') AND created < ?",
            (self.clock() - KEEP,),
        )


def run_one(jobs: Jobs, handlers: dict[str, Callable[[Job], str]]) -> bool:
    """Run the next job. False = there was nothing to do."""
    job = jobs.take()
    if job is None:
        return False
    start = time.perf_counter()
    try:
        if job.tries > MAX_TRIES:  # its worker died every time: it may be the reason
            raise RuntimeError("stopped too many times")
        jobs.finish(job, handlers[job.kind](job))
        ok, error = True, ""
    except Exception as e:  # noqa: BLE001 - a bad job must not stop the worker
        jobs.fail(job, f"{type(e).__name__}: {e}")
        ok, error = False, type(e).__name__
    log.info(
        "job finished",
        extra={
            "job": job.id,
            "user": job.user_id,
            "kind": job.kind,
            "ok": ok,
            "failed_with": error,
            "try": job.tries,
            "ms": round(1000 * (time.perf_counter() - start)),
        },
    )
    return True


def work(
    jobs: Jobs,
    handlers: dict,
    stop: threading.Event,
    idle: float = 1.0,
    tick: Callable[[], None] = lambda: None,
) -> None:
    """The worker loop. Problems with the database do not end it: it waits and goes on.
    `tick` runs every TICK seconds, for things that must happen at a certain time."""
    cleaned = ticked = 0.0
    while not stop.is_set():
        try:
            if time.time() - cleaned > 3600:
                jobs.clean()
                cleaned = time.time()
            if time.time() - ticked > TICK:
                ticked = time.time()
                tick()
            busy = run_one(jobs, handlers)
        except Exception as e:  # noqa: BLE001
            log.error("worker problem", extra={"failed_with": type(e).__name__})
            busy, wait = False, 5.0
        else:
            wait = idle
        if not busy:
            stop.wait(wait)
