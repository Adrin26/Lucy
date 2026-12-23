"""Rate limits and locks: in Redis for the service, in memory for one process."""

import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger("lucy.limits")


class Busy(Exception):
    """Somebody else holds the lock."""


class MemoryLimits:
    def __init__(self):
        self.mutex = threading.Lock()
        self.counts: dict[str, tuple[int, float]] = {}
        self.held: set[str] = set()

    def hit(self, key: str, limit: int, seconds: int) -> int:
        """Count one use. 0 = allowed, else the seconds to wait."""
        with self.mutex:
            now = time.monotonic()
            self.counts = {k: v for k, v in self.counts.items() if v[1] > now}
            count, ends = self.counts.get(key, (0, now + seconds))
            self.counts[key] = (count + 1, ends)
            return 0 if count < limit else max(1, round(ends - now))

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        with self.mutex:
            if key in self.held:
                raise Busy
            self.held.add(key)
        try:
            yield
        finally:
            with self.mutex:
                self.held.discard(key)

    def ping(self) -> None:
        pass


class RedisLimits:
    # Delete the lock only if it is still ours: it may have expired and have a new owner.
    RELEASE = "if redis.call('get',KEYS[1])==ARGV[1] then return redis.call('del',KEYS[1]) end"
    RENEW = (
        "if redis.call('get',KEYS[1])==ARGV[1] then "
        "return redis.call('pexpire',KEYS[1],ARGV[2]) end"
    )
    LEASE = 30.0
    # One script, so a crash cannot leave a counter that never expires.
    HIT = (
        "local n=redis.call('incr',KEYS[1]) "
        "if n==1 then redis.call('expire',KEYS[1],ARGV[1]) end "
        "return {n,redis.call('ttl',KEYS[1])}"
    )

    def __init__(self, url: str):
        import redis

        self.redis = redis.Redis.from_url(url, socket_timeout=3, socket_connect_timeout=3)

    def hit(self, key: str, limit: int, seconds: int) -> int:
        count, wait = self.redis.eval(self.HIT, 1, f"lucy:rate:{key}", seconds)
        return 0 if count <= limit else max(1, wait)

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        """Held for LEASE seconds, and renewed while we work. If this process is killed, the
        renewals stop and the conversation is free again after LEASE seconds."""
        name, owner = f"lucy:lock:{key}", uuid.uuid4().hex
        lease = int(self.LEASE * 1000)
        if not self.redis.set(name, owner, nx=True, px=lease):
            raise Busy
        done = threading.Event()

        def renew() -> None:
            while not done.wait(self.LEASE / 3):
                try:
                    self.redis.eval(self.RENEW, 1, name, owner, lease)
                except Exception as e:  # noqa: BLE001 - Redis restarts: try again
                    log.warning("lock not renewed", extra={"failed_with": type(e).__name__})

        threading.Thread(target=renew, daemon=True).start()
        try:
            yield
        finally:
            done.set()
            try:
                self.redis.eval(self.RELEASE, 1, name, owner)
            except Exception as e:  # noqa: BLE001 - it ends by itself; keep the answer
                log.warning("lock not released", extra={"failed_with": type(e).__name__})

    def ping(self) -> None:
        self.redis.ping()


def open_limits(settings) -> MemoryLimits | RedisLimits:
    if settings.redis_url:
        return RedisLimits(settings.redis_url.get_secret_value())
    return MemoryLimits()
