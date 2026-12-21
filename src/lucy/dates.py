"""Date words -> dates, in code. Models copy the words; they do not calculate."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import dateparser

from lucy.tools.clock import DEFAULT_TZ


def local_now() -> datetime:
    """Current local time without tzinfo (the calendar stores local times)."""
    return datetime.now(ZoneInfo(DEFAULT_TZ)).replace(tzinfo=None)


def local_today() -> date:
    return local_now().date()


def parse_date(text: str, today: date) -> date | None:
    text = text.strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    parsed = dateparser.parse(
        text,
        settings={
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": datetime(today.year, today.month, today.day),
        },
    )
    return parsed.date() if parsed else None


def calendar_table(today: date, days: int = 14) -> str:
    """A lookup table, so the model reads dates instead of calculating them."""
    lines = []
    for n in range(days):
        d = today + timedelta(days=n)
        label = " (today)" if n == 0 else " (tomorrow)" if n == 1 else ""
        lines.append(f"{d:%a %Y-%m-%d}{label}")
    return "\n".join(lines)
