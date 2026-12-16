"""Request context middleware: a request ID, timing headers and one access-log line per request.

It is written as a plain ASGI middleware (not BaseHTTPMiddleware): it adds no overhead for streaming
and it keeps the ContextVar with the request ID visible to the endpoint code. It never reads the
request body, so request texts cannot end up in the logs.
"""
import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import error_response
from .logging_config import request_id_var

log = logging.getLogger("app.access")
VALID_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")      # a client-sent ID is accepted only if it looks harmless


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 2)


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        sent = Headers(scope=scope).get("x-request-id", "")
        request_id = sent if VALID_ID.match(sent) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status = 500
        started = False

        async def send_with_headers(message: Message) -> None:
            nonlocal status, started
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["Server-Timing"] = f"app;dur={_ms(start)}"
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        except Exception:
            # Handled here, not in an exception handler, so that even a 500 carries the request ID.
            log.exception("unhandled error")
            if started:
                raise
            await error_response(500, "internal_error", "unexpected server error")(scope, receive, send_with_headers)
        finally:
            log.info("request", extra={"method": scope["method"], "path": scope["path"],
                                       "status": status, "duration_ms": _ms(start)})
            request_id_var.reset(token)
