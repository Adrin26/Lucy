"""Tests of the storage run on SQLite, and also on Postgres and Redis when these are set
(CI always does):  LUCY_TEST_DATABASE_URL, LUCY_TEST_REDIS_URL"""

import os
from pathlib import Path

import pytest

from lucy.config import Settings

POSTGRES = os.environ.get("LUCY_TEST_DATABASE_URL")
REDIS = os.environ.get("LUCY_TEST_REDIS_URL")


@pytest.fixture(params=["local", "servers"])
def service_settings(request, tmp_path: Path) -> Settings:
    options = {
        "data_dir": tmp_path,
        "user_id": "owner",
        "jwt_secret": "x" * 40,
        "mcp_config": tmp_path / "mcp.json",
        "max_open_users": 2,
    }
    if request.param == "servers":
        if not (POSTGRES and REDIS):
            pytest.skip("set LUCY_TEST_DATABASE_URL and LUCY_TEST_REDIS_URL")
        import psycopg
        import redis

        if "test" not in POSTGRES.rpartition("/")[2]:
            pytest.exit("the test database is emptied: its name must contain 'test'")
        with psycopg.connect(POSTGRES, autocommit=True) as conn:
            conn.execute("DROP SCHEMA public CASCADE")
            conn.execute("CREATE SCHEMA public")
        client = redis.Redis.from_url(REDIS)
        for key in client.scan_iter("lucy:*"):
            client.delete(key)
        options |= {"database_url": POSTGRES, "redis_url": REDIS}
    return Settings(_env_file=None, **options)
