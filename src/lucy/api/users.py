"""Accounts and login tokens.

There is no public sign-up: the owner adds people with `lucy users add NAME`.
Passwords are stored as scrypt hashes: slow on purpose, so a stolen table is hard to guess.
"""

import hashlib
import hmac
import os
import re
from datetime import UTC, datetime, timedelta

import jwt

from lucy.config import Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    password TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    created TEXT NOT NULL
);
"""
# Also a folder name and a collection name, so only safe characters.
NAME = re.compile(r"^[a-z][a-z0-9_]{1,30}$")
MIN_PASSWORD = 10
ALGORITHM = "HS256"


class UserError(ValueError):
    """A problem the caller can fix."""


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    # 128 * n * r = 32 MB of memory per try.
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=2**26)
    return f"{salt.hex()}${key.hex()}"


def password_ok(password: str, saved: str) -> bool:
    salt = bytes.fromhex(saved.split("$")[0])
    return hmac.compare_digest(hash_password(password, salt), saved)


# Checked when the name does not exist, so the answer takes as long as for a real one.
_NOBODY = hash_password("nobody", b"0" * 16)


class Users:
    def __init__(self, db):
        self.db = db
        db.create(SCHEMA)

    def add(self, name: str, password: str) -> None:
        if not NAME.match(name):
            raise UserError("use 2-31 characters: a-z, 0-9 and _, starting with a letter")
        if len(password) < MIN_PASSWORD:
            raise UserError(f"the password needs at least {MIN_PASSWORD} characters")
        if self._get(name):
            raise UserError(f"user '{name}' exists already")
        self.db.execute(
            "INSERT INTO users (id, password, created) VALUES (?, ?, ?)",
            (name, hash_password(password), datetime.now(UTC).isoformat(timespec="seconds")),
        )

    def set_password(self, name: str, password: str) -> None:
        """Also ends every login of this user: old tokens hold the old version."""
        if len(password) < MIN_PASSWORD:
            raise UserError(f"the password needs at least {MIN_PASSWORD} characters")
        done = self.db.execute(
            "UPDATE users SET password = ?, version = version + 1 WHERE id = ?",
            (hash_password(password), name),
        )
        if done.rowcount == 0:
            raise UserError(f"there is no user '{name}'")

    def names(self) -> list[str]:
        return [r["id"] for r in self.db.execute("SELECT id FROM users ORDER BY id")]

    def _get(self, name: str):
        return self.db.execute("SELECT * FROM users WHERE id = ?", (name,)).fetchone()

    def login(self, name: str, password: str) -> bool:
        row = self._get(name)
        return password_ok(password, row["password"] if row else _NOBODY) and row is not None

    def token(self, name: str, settings: Settings, minutes: int | None = None) -> str:
        minutes = settings.token_minutes if minutes is None else minutes
        claims = {
            "sub": name,
            "ver": self._get(name)["version"],
            "exp": datetime.now(UTC) + timedelta(minutes=minutes),
        }
        return jwt.encode(claims, settings.jwt_secret.get_secret_value(), ALGORITHM)

    def from_token(self, token: str, settings: Settings) -> str | None:
        try:
            claims = jwt.decode(
                token,
                settings.jwt_secret.get_secret_value(),
                algorithms=[ALGORITHM],  # never trust the algorithm named in the token
                options={"require": ["exp", "sub"]},
            )
        except jwt.InvalidTokenError:
            return None
        row = self._get(claims["sub"])
        return claims["sub"] if row and row["version"] == claims.get("ver") else None
