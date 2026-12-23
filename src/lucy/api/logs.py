"""One JSON object per line, so a log tool can search and count them.

Never log what users write: only ids, sizes, times and results."""

import json
import logging
import sys
import traceback
from contextvars import ContextVar
from datetime import UTC, datetime

from lucy.safety import redact

request_id: ContextVar[str] = ContextVar("request_id", default="-")
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": redact(record.getMessage()),
            "request_id": request_id.get(),
            **{k: v for k, v in vars(record).items() if k not in _STANDARD},
        }
        if record.exc_info:
            # Where, and which kind; not the message: it can quote what the user wrote.
            kind, _, trace = record.exc_info
            entry["error"] = kind.__name__
            entry["trace"] = "".join(traceback.format_tb(trace)[-8:])
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logs(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    logging.getLogger("uvicorn.access").disabled = True  # we write our own request line
    logging.getLogger("httpx").setLevel("WARNING")
