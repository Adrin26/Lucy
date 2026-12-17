"""Long-term memory: short facts about the user, saved in a LangGraph store.

The store is a key-value database organised by "namespace" (like folders):
    ("users", "<user_id>", "memories")  ->  { "<id>": {"text": ..., "created": ...} }
"""

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from langgraph.store.base import BaseStore

MAX_FACT_LENGTH = 300

# Never keep secrets in memory: they would be sent to the model on every turn.
_SECRET_WORDS = re.compile(r"\b(password|passcode|pin|cvv|otp|api[ _-]?key|secret)\b", re.I)
_LONG_NUMBER = re.compile(r"\d[\d -]{10,}\d")  # card / account / IC numbers


@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    created: str


def namespace(user_id: str) -> tuple[str, ...]:
    return ("users", user_id, "memories")


def check_fact(text: str) -> str | None:
    """Return a reason to refuse this fact, or None if it is fine to save."""
    if not text.strip():
        return "the fact is empty"
    if len(text) > MAX_FACT_LENGTH:
        return f"the fact is too long (max {MAX_FACT_LENGTH} characters); keep it short"
    if _SECRET_WORDS.search(text) or _LONG_NUMBER.search(text):
        return "it looks like a secret or an ID number, which must not be stored"
    return None


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def find_duplicate(store: BaseStore, user_id: str, text: str) -> Fact | None:
    wanted = _normalise(text)
    return next((f for f in list_facts(store, user_id) if _normalise(f.text) == wanted), None)


def add_fact(store: BaseStore, user_id: str, text: str) -> Fact:
    fact = Fact(uuid.uuid4().hex[:8], text.strip(), datetime.now(UTC).isoformat(timespec="seconds"))
    store.put(namespace(user_id), fact.id, {"text": fact.text, "created": fact.created})
    return fact


def list_facts(store: BaseStore, user_id: str, limit: int = 100) -> list[Fact]:
    items = store.search(namespace(user_id), limit=limit)
    facts = [Fact(i.key, i.value["text"], i.value.get("created", "")) for i in items]
    return sorted(facts, key=lambda f: f.created)


def delete_fact(store: BaseStore, user_id: str, fact_id: str) -> bool:
    if store.get(namespace(user_id), fact_id) is None:
        return False
    store.delete(namespace(user_id), fact_id)
    return True


def clear_facts(store: BaseStore, user_id: str) -> int:
    facts = list_facts(store, user_id, limit=1000)
    for f in facts:
        store.delete(namespace(user_id), f.id)
    return len(facts)


def format_facts(facts: list[Fact]) -> str:
    if not facts:
        return "(nothing yet)"
    return "\n".join(f"- [{f.id}] {f.text}" for f in facts)
