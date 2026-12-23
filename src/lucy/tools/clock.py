"""Date and time tool. The model has no clock: without this it guesses 'today'."""

import os
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

DEFAULT_TZ = "Asia/Kuala_Lumpur"


def now(tz: ZoneInfo) -> datetime:
    """The one clock every part of Lucy reads. The evals (Phase 8) stop it at a fixed local
    time with LUCY_FAKE_NOW, so that "Thursday" means the same date in every eval run."""
    if fake := os.environ.get("LUCY_FAKE_NOW"):
        return datetime.fromisoformat(fake).replace(tzinfo=ZoneInfo(DEFAULT_TZ)).astimezone(tz)
    return datetime.now(tz)


@tool
def get_current_datetime(timezone: str = DEFAULT_TZ) -> str:
    """Get the current date, time and weekday. Use this before answering anything
    about 'today', 'tomorrow', 'this week', or how long until a date.

    timezone: an IANA name such as "Asia/Kuala_Lumpur" or "Europe/London".
    """
    try:
        moment = now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return f"Error: unknown timezone '{timezone}'. Use an IANA name like 'Asia/Tokyo'."
    return moment.strftime(f"%A, %Y-%m-%d %H:%M ({timezone})")
