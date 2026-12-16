"""Date and time tool. The model has no clock: without this it guesses 'today'."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool

DEFAULT_TZ = "Asia/Kuala_Lumpur"


@tool
def get_current_datetime(timezone: str = DEFAULT_TZ) -> str:
    """Get the current date, time and weekday. Use this before answering anything
    about 'today', 'tomorrow', 'this week', or how long until a date.

    timezone: an IANA name such as "Asia/Kuala_Lumpur" or "Europe/London".
    """
    try:
        now = datetime.now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return f"Error: unknown timezone '{timezone}'. Use an IANA name like 'Asia/Tokyo'."
    return now.strftime(f"%A, %Y-%m-%d %H:%M ({timezone})")
