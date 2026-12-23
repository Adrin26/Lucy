"""Open the checkpointer (short-term) and store (long-term), in SQLite or Postgres."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from lucy.config import Settings, get_settings


@dataclass
class Memory:
    checkpointer: BaseCheckpointSaver  # saves every thread's messages after each step
    store: BaseStore  # key-value store for long-term facts


@contextmanager
def open_memory(settings: Settings | None = None) -> Iterator[Memory]:
    settings = settings or get_settings()
    if settings.database_url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.store.postgres import PostgresStore

        from lucy.db import open_pool

        pool = open_pool(settings.database_url.get_secret_value())
        try:
            saver, facts = PostgresSaver(pool), PostgresStore(pool)
            saver.setup()
            facts.setup()
            yield Memory(saver, facts)
        finally:
            pool.close()
        return

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # Two connections: the checkpointer and the store each manage their own
    # transactions, and sharing one connection makes them clash.
    # check_same_thread=False: the agent runs tools in worker threads.
    # isolation_level=None: the store issues its own BEGIN/COMMIT.
    saver_conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    store_conn = sqlite3.connect(settings.db_path, check_same_thread=False, isolation_level=None)
    try:
        checkpointer = SqliteSaver(saver_conn)
        checkpointer.setup()
        store = SqliteStore(store_conn)
        store.setup()
        yield Memory(checkpointer, store)
    finally:
        saver_conn.close()
        store_conn.close()


def list_threads(checkpointer: BaseCheckpointSaver) -> list[str]:
    seen: dict[str, None] = {}
    for checkpoint in checkpointer.list(None):
        seen.setdefault(checkpoint.config["configurable"]["thread_id"], None)
    return sorted(seen)
