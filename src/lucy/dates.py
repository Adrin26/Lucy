"""Date words -> dates, in code. Models copy the words; they do not calculate."""

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import dateparser

from lucy.tools.clock import DEFAULT_TZ, now


def local_now() -> datetime:
    """Current local time without tzinfo (the calendar stores local times)."""
    return now(ZoneInfo(DEFAULT_TZ)).replace(tzinfo=None)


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


# ---------- does a date or time contradict what the user said? ----------

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def iso_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _day_words(text: str, today: date) -> tuple[set[int], set[date]]:
    words = re.findall(r"[a-z]+", text.lower())
    weekdays = {_WEEKDAYS.index(w) for w in words if w in _WEEKDAYS}
    exact = {today} if "today" in words or "tonight" in words else set()
    if "tomorrow" in words:
        exact.add(today + timedelta(days=1))
    return weekdays, exact


def meant_dates(text: str, today: date) -> list[date]:
    """The next date for every day word in the text."""
    weekdays, exact = _day_words(text, today)
    next_days = {today + timedelta(days=(w - today.weekday()) % 7 or 7) for w in weekdays}
    return sorted(exact | next_days)


def date_problem(args: dict, said: list[str], today: date) -> str | None:
    """Does a date in a tool call contradict the day words the user used?

    qwen2.5 turned "Thursday" into a Tuesday, and kept it even when the tool's answer
    said "Tue". `said` is newest first: "make it Wednesday" replaces an earlier
    "tomorrow". With no day word there is nothing to check, and approval is the guard."""
    for text in said:
        weekdays, exact = _day_words(text, today)
        if weekdays or exact:
            break
    else:
        return None
    for value in args.values():
        day = iso_date(value)
        if day is None or day in exact or day.weekday() in weekdays:
            continue
        meant = exact | {today + timedelta(days=(w - today.weekday()) % 7 or 7) for w in weekdays}
        options = " or ".join(f"{d:%A} {d}" for d in sorted(meant))
        return f"{day} is a {day:%A}, but the user means {options}"
    return None


_CLOCK = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b|\b([01]?\d|2[0-3]):([0-5]\d)\b", re.I)
# "after 3pm", "between 2 and 5pm": a limit, not the start time.
_RANGE = re.compile(
    r"\b(after|before|between|from|until|till|by|around|about|earliest|latest)\b", re.I
)


def clock_times(text: str) -> set[str]:
    """Clock times in the text, as HH:MM. "5pm" -> {"17:00"}."""
    times = set()
    for hour, minute, half, hour24, minute24 in _CLOCK.findall(text):
        if half:
            hours = int(hour) % 12 + (12 if half.lower() == "pm" else 0)
            times.add(f"{hours:02}:{minute or '00'}")
        else:
            times.add(f"{int(hour24):02}:{minute24}")
    return times


def time_problem(args: dict, said: list[str]) -> str | None:
    """Does a start time contradict the time the user gave?

    Asked for 5pm, qwen2.5 searched 15:00-17:00 for free time and booked 15:00."""
    start = clock_times(str(args.get("start_time", "")))
    meant = next((times for text in said if (times := clock_times(text))), set())
    if not start or not meant or start <= meant or any(_RANGE.search(text) for text in said):
        return None
    return f"start_time is {start.pop()}, but the user means {' or '.join(sorted(meant))}"
