"""Lucy's own MCP server: calendar and tasks for any MCP client.

    python -m lucy.mcp.server        # speaks MCP over stdin/stdout

Clients: Lucy herself (lucy/mcp/client.py), Claude Code, Claude Desktop, MCP Inspector.
Never print() here: stdout carries the protocol, and extra text breaks it.

The server does what it is told. Asking the user for approval is the CLIENT's job.
"""

import uuid
from datetime import date, datetime, time, timedelta

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from lucy.calendar.store import CalendarError, open_calendar
from lucy.dates import local_now, local_today, parse_date
from lucy.tasks.store import TaskAction, format_tasks, open_tasks

server = FastMCP(
    "lucy",
    instructions="Lucy's calendar and task list. Times are local (Malaysia).",
    log_level="WARNING",
)

# Hints for clients. A careful client does not trust them (see client.py).
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DELETE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)


def _day(text: str) -> date:
    day = parse_date(text, local_today())
    if day is None:
        raise CalendarError(f'could not understand the day "{text}"; use YYYY-MM-DD')
    return day


def _time(text: str) -> time:
    try:
        return time.fromisoformat(text.strip())
    except ValueError:
        raise CalendarError(f'"{text}" is not a time; use 24-hour HH:MM, e.g. 14:30') from None


# ---------- calendar ----------


@server.tool(annotations=READ)
def list_events(day: str = "", days: int = 0) -> str:
    """List calendar events with their ids. Leave both empty to see the next 30 days:
    do that to find an event when the user did not say which day it is on.
    `day` is a day word ("Thursday", "tomorrow") or YYYY-MM-DD; `days` is how many days
    to show from there (a week = 7). For "this week" use "today" and 7."""
    first = _day(day or "today")
    days = min(days, 60) if days > 0 else (1 if day else 30)
    start = datetime.combine(first, time())
    with open_calendar() as cal:
        events = cal.between(start, start + timedelta(days=days))
    period = f"{first:%a %Y-%m-%d}" + (f" and the next {days - 1} days" if days > 1 else "")
    return f"Events on {period}:\n" + ("\n".join(map(str, events)) or "(no events)")


@server.tool(annotations=READ)
def find_free_slots(
    day: str, minutes: int = 30, earliest: str = "09:00", latest: str = "18:00"
) -> str:
    """Find free time on one day. `day` is a day word ("Thursday") or YYYY-MM-DD.
    `earliest` and `latest` limit the search (24-hour HH:MM)."""
    when = _day(day)
    if minutes < 1:
        raise CalendarError("minutes must be 1 or more")
    window = (_time(earliest), _time(latest))
    note = ""
    with open_calendar() as cal:
        slots = cal.free_slots(when, minutes, *window, local_now())
        if not slots:  # say what was searched, and what IS free, so the model can go on
            note = f"Nothing free for {minutes} minutes between {earliest} and {latest}. "
            slots = cal.free_slots(when, minutes, time(8), time(21), local_now())
    if not slots:
        return f"No free period of {minutes} minutes on {when:%a %Y-%m-%d}."
    lines = [f"- {a:%H:%M} to {b:%H:%M}" for a, b in slots]
    return f"{note}Free on {when:%a} {when.isoformat()} (any start time inside these works):\n" + (
        "\n".join(lines)
    )


@server.tool(annotations=WRITE)
def book_event(
    title: str, date: str, start_time: str, minutes: int = 30, attendees: str = ""
) -> str:
    """Book an event. `date` must be YYYY-MM-DD (not a day word), `start_time` is 24-hour
    HH:MM. `attendees` is names separated by commas. Refuses times that are taken."""
    try:
        day = datetime.strptime(date.strip(), "%Y-%m-%d").date()
    except ValueError:
        raise CalendarError(f'date must be YYYY-MM-DD, got "{date}"') from None
    start = datetime.combine(day, _time(start_time))
    with open_calendar() as cal:
        event = cal.book(title, start, minutes, attendees, local_now())
    note = " No invitation was sent: this calendar is local." if event.attendees else ""
    return f"Booked {event}.{note}"


@server.tool(annotations=DELETE)
def cancel_event(event_id: int) -> str:
    """Cancel an event by its id. Call list_events first to find the id."""
    with open_calendar() as cal:
        try:
            cal.cancel(event_id)
        except CalendarError as e:
            # Models invent ids. With the real ones in the error, the next call is right.
            start = local_now()
            events = "\n".join(map(str, cal.between(start, start + timedelta(days=30))))
            raise CalendarError(f"{e}. The events are:\n{events or '(none)'}") from None
    return f"Cancelled event #{event_id}."


# ---------- tasks (for other clients; Lucy uses her own task workflow) ----------


@server.tool(annotations=READ)
def list_tasks(include_done: bool = False) -> str:
    """Show Lucy's task list."""
    with open_tasks() as tasks:
        return format_tasks(tasks.list_tasks(include_done))


@server.tool(annotations=WRITE)
def add_task(title: str, due: date | None = None, remind_on: date | None = None) -> str:
    """Add a task. Dates are YYYY-MM-DD."""
    action = TaskAction(kind="create", title=title, due=due, remind_on=remind_on)
    with open_tasks() as tasks:
        result = tasks.apply(action, f"mcp:{uuid.uuid4().hex}")
    return f"Added task #{result['task_id']}: {title}"


@server.tool(annotations=WRITE)
def complete_task(task_id: int) -> str:
    """Mark a task as done. Call list_tasks first to find the id."""
    action = TaskAction(kind="complete", task_id=task_id)
    with open_tasks() as tasks:
        result = tasks.apply(action, f"mcp:{uuid.uuid4().hex}")
    if not result["ok"]:
        raise CalendarError(result["error"])
    return f"Completed task #{task_id}: {result['title']}"


# ---------- the other two MCP building blocks ----------


@server.resource("lucy://today", mime_type="text/plain")
def today() -> str:
    """Today's events and all open tasks (a resource: data the client can attach)."""
    return f"{list_events('today')}\n\nOpen tasks:\n{list_tasks()}"


@server.prompt()
def plan_my_day() -> str:
    """A prompt the user can pick in their client."""
    return f"Plan my day. Put fixed events first, then fit tasks around them.\n\n{today()}"


if __name__ == "__main__":
    server.run()
