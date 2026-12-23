"""Phase 9: one small interface over two databases.

SQLite for the command line, tests and evals; Postgres for the service (several processes
write at the same time). The stores write one kind of SQL, with `?` for values, and use:

    db.execute(sql, values)        -> rows, .rowcount, .fetchone()
    with db.transaction("name"):   -> all or nothing; one holder of "name" at a time
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from lucy.config import Settings, get_settings


class Result:
    """Rows that are already read, so no connection stays busy behind them."""

    def __init__(self, rows: list, rowcount: int):
        self.rows, self.rowcount = rows, rowcount

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list:
        return self.rows

    def __iter__(self):
        return iter(self.rows)


class SqliteDb:
    def __init__(self, path):
        # Transactions are written out below (isolation_level=None = no hidden ones).
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()  # one connection: one thread at a time

    def execute(self, sql: str, values: tuple = ()) -> Result:
        with self.lock:
            cursor = self.conn.execute(sql, values)
            return Result(cursor.fetchall(), cursor.rowcount)

    def create(self, schema: str) -> None:
        with self.lock:
            self.conn.executescript(schema)

    @contextmanager
    def transaction(self, name: str = "") -> Iterator[None]:
        with self.lock:
            # IMMEDIATE takes the write lock now, so what we read stays true until COMMIT.
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def close(self) -> None:
        self.conn.close()


class PostgresDb:
    """A pool, not one connection: a broken connection (database restart) is replaced."""

    def __init__(self, url: str, size: int = 10):
        self.pool = open_pool(url, size)
        self.local = threading.local()  # the connection of this thread's transaction

    def execute(self, sql: str, values: tuple = ()) -> Result:
        sql = sql.replace("%", "%%").replace("?", "%s")
        if conn := getattr(self.local, "conn", None):
            return self._run(conn, sql, values)
        with self.pool.connection() as conn:
            return self._run(conn, sql, values)

    @staticmethod
    def _run(conn, sql, values) -> Result:
        cursor = conn.execute(sql, values)
        return Result(cursor.fetchall() if cursor.description else [], cursor.rowcount)

    def create(self, schema: str) -> None:
        schema = schema.replace(
            "INTEGER PRIMARY KEY AUTOINCREMENT", "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY"
        ).replace(" REAL", " DOUBLE PRECISION")
        # Two processes that start together must not create the same table at once.
        with self.transaction("schema"):
            # Several statements in one text: Postgres cannot prepare that.
            self.local.conn.execute(schema, prepare=False)

    @contextmanager
    def transaction(self, name: str = "") -> Iterator[None]:
        with self.pool.connection() as conn, conn.transaction():
            if name:  # released by Postgres at the end, also after a crash
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (name,))
            self.local.conn = conn
            try:
                yield
            finally:
                self.local.conn = None

    def close(self) -> None:
        self.pool.close()


def open_pool(url: str, size: int = 10):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    return ConnectionPool(
        url,
        min_size=1,
        max_size=size,
        open=True,
        timeout=10,  # wait this long for a free connection, then fail
        check=ConnectionPool.check_connection,  # test it before use
        # LangGraph needs these three.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )


def connect(settings: Settings, size: int = 10) -> SqliteDb | PostgresDb:
    if settings.database_url:
        return PostgresDb(settings.database_url.get_secret_value(), size)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return SqliteDb(settings.db_path)


@contextmanager
def open_db(settings: Settings | None = None, size: int = 10):
    db = connect(settings or get_settings(), size)
    try:
        yield db
    finally:
        db.close()
