"""One error format for the whole API: {"error": {"code": ..., "message": ..., "fields": [...]}}.

Request texts are never echoed back in an error: FastAPI's default 422 body contains the rejected input.
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .batchfile import UploadError
from .core import EmptyAfterPreprocessing, ModeNotAvailable
from .logging_config import request_id_var

HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}


def error_response(status: int, code: str, message: str, fields=None) -> JSONResponse:
    body = {"code": code, "message": message, "request_id": request_id_var.get()}
    if fields is not None:
        body["fields"] = fields
    return JSONResponse({"error": body}, status_code=status)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        fields = [{"where": ".".join(str(part) for part in e["loc"]), "message": e["msg"]} for e in exc.errors()]
        return error_response(422, "validation_error", "the request is not valid", fields)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error_response(exc.status_code, HTTP_CODES.get(exc.status_code, "http_error"), str(exc.detail))

    @app.exception_handler(ModeNotAvailable)
    async def mode_not_available(request: Request, exc: ModeNotAvailable):
        return error_response(503, "mode_not_available", f"mode '{exc.args[0]}' is not available: its model is not loaded")

    @app.exception_handler(UploadError)
    async def upload_error(request: Request, exc: UploadError):
        return error_response(exc.status, exc.code, exc.message)

    @app.exception_handler(EmptyAfterPreprocessing)
    async def empty_text(request: Request, exc: EmptyAfterPreprocessing):
        return error_response(422, "empty_after_preprocessing", str(exc))
