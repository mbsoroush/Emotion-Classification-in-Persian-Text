"""Logging tests: the JSON format and the LOG_FORMAT setting."""
import json
import logging

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import JsonFormatter, RequestIdFilter, request_id_var


def make_record(message="request", exc_info=None, **extra):
    record = logging.LogRecord("app.access", logging.INFO, __file__, 1, message, None, exc_info)
    for name, value in extra.items():
        setattr(record, name, value)
    RequestIdFilter().filter(record)
    return record


def test_json_formatter_writes_one_json_object_with_the_request_id():
    token = request_id_var.set("abc12345")
    try:
        record = make_record(method="POST", path="/v1/predict", status=200, duration_ms=3.5)
    finally:
        request_id_var.reset(token)
    data = json.loads(JsonFormatter().format(record))
    assert data["message"] == "request" and data["level"] == "INFO" and data["request_id"] == "abc12345"
    assert (data["method"], data["path"], data["status"], data["duration_ms"]) == ("POST", "/v1/predict", 200, 3.5)
    assert data["time"].endswith("+00:00")


def test_outside_a_request_the_id_is_a_dash_and_exceptions_are_included():
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        record = make_record("failed", exc_info=sys.exc_info())
    data = json.loads(JsonFormatter().format(record))
    assert data["request_id"] == "-" and "ValueError: boom" in data["exception"]


def test_log_format_setting(monkeypatch):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    assert Settings(_env_file=None).log_format == "text"
    monkeypatch.setenv("LOG_FORMAT", "json")
    assert Settings(_env_file=None).log_format == "json"
    monkeypatch.setenv("LOG_FORMAT", "xml")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
