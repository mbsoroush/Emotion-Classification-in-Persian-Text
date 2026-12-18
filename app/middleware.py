"""Request context middleware: a request ID, timing headers and one access-log line per request.

It is written as a plain ASGI middleware (not BaseHTTPMiddleware): it adds no overhead for streaming
and it keeps the ContextVar with the request ID visible to the endpoint code. It never reads the
request body, so request texts cannot end up in the logs.
"""
import logging
import re
import time
import uuid
from typing import Optional

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import error_response
from .logging_config import request_id_var
from .metrics import Metrics

log = logging.getLogger("app.access")
VALID_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")      # a client-sent ID is accepted only if it looks harmless
QUIET_PATHS = {"/livez", "/readyz", "/health", "/metrics"}     # probes and scrapes are logged at DEBUG only


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 2)


def known_paths(app) -> frozenset:
    """Every path the app serves, taken from the public OpenAPI schema (no router internals involved).

    This works because the API has no path parameters: a request path is then its own route label.
    With a route like /items/{id} you would need the route template instead.
    """
    paths = set(app.openapi()["paths"])
    paths |= {"/", "/metrics"}                                  # routes that are hidden from the schema
    for name in ("docs_url", "redoc_url", "openapi_url", "swagger_ui_oauth2_redirect_url"):
        if getattr(app, name, None):
            paths.add(getattr(app, name))
    return frozenset(paths)


def _route_label(path: str, known: frozenset) -> str:
    """The label for a request path. Unknown paths share one label: raw paths would create endless metric series."""
    if path.startswith("/static/"):
        return "/static"
    return path if path in known else "unmatched"


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, metrics: Optional[Metrics] = None, known_paths: frozenset = frozenset()) -> None:
        self.app = app
        self.metrics = metrics
        self.known_paths = known_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        sent = Headers(scope=scope).get("x-request-id", "")
        request_id = sent if VALID_ID.match(sent) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        route_label = _route_label(scope["path"], self.known_paths)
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
            seconds = time.perf_counter() - start
            level = logging.DEBUG if scope["path"] in QUIET_PATHS else logging.INFO
            duration_ms = round(1000 * seconds, 2)
            log.log(level, "%s %s %s %.1f ms", scope["method"], scope["path"], status, duration_ms,
                    extra={"method": scope["method"], "path": scope["path"], "status": status,
                           "duration_ms": duration_ms})
            if self.metrics is not None:
                self.metrics.observe_request(scope["method"], route_label, status, seconds)
            request_id_var.reset(token)


OVERHEAD = 16_000        # room for the multipart envelope around the file


class UploadLimitMiddleware:
    """Rejects a too big upload from its Content-Length header, before the body is read.

    The endpoint checks the real size again after reading. A reverse proxy in front of the service
    should have its own body-size limit as well.
    """

    def __init__(self, app: ASGIApp, max_bytes: int, path: str = "/v1/predict/file") -> None:
        self.app, self.max_bytes, self.path = app, max_bytes, path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] == self.path:
            length = Headers(scope=scope).get("content-length", "")
            if length.isdigit() and int(length) > self.max_bytes + OVERHEAD:
                response = error_response(413, "file_too_large", f"the upload is bigger than {self.max_bytes} bytes")
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
