"""Logging set-up: a request ID on every log line and an optional JSON format.

Only the "app" loggers are configured here; uvicorn keeps its own logging.
"""
import contextvars
import json
import logging
from datetime import datetime, timezone

# Holds the ID of the request that is being handled ("-" outside a request). A ContextVar is the
# right tool: every request has its own value, even when many requests run at the same time.
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

EXTRA_FIELDS = ("method", "path", "status", "duration_ms")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: easy for log tools to search and filter."""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for name in EXTRA_FIELDS:
            if hasattr(record, name):
                data[name] = getattr(record, name)
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    logger = logging.getLogger("app")
    for old in [h for h in logger.handlers if getattr(h, "_configured_by_app", False)]:
        logger.removeHandler(old)                      # create_app() can run many times (tests)
    handler = logging.StreamHandler()
    handler._configured_by_app = True
    handler.addFilter(RequestIdFilter())
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level)
