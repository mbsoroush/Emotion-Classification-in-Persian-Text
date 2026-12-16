"""Middleware tests: request ID, timing header, access log, 500 handling and GZip."""
import logging

from fastapi.testclient import TestClient

from app.core import EmotionPredictor
from app.dependencies import get_predictor
from app.main import create_app
from tests.test_api import MODES, client_for, full_backends

SECRET = "این-متن-نباید-در-لاگ-باشد"


def test_every_response_has_a_request_id_and_a_timing_header():
    with client_for(full_backends()) as client:
        response = client.get("/health")
        assert len(response.headers["X-Request-ID"]) == 32
        assert response.headers["Server-Timing"].startswith("app;dur=")


def test_a_harmless_client_id_is_kept_and_a_strange_one_is_replaced():
    with client_for(full_backends()) as client:
        kept = client.get("/health", headers={"X-Request-ID": "client-id-12345"})
        assert kept.headers["X-Request-ID"] == "client-id-12345"
        replaced = client.get("/health", headers={"X-Request-ID": "no spaces allowed here"})
        assert replaced.headers["X-Request-ID"] != "no spaces allowed here"
        assert len(replaced.headers["X-Request-ID"]) == 32


def test_error_body_carries_the_same_request_id():
    with client_for(full_backends()) as client:
        response = client.post("/v1/predict", json={"text": "   "})
        assert response.status_code == 422
        assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]


def test_access_log_has_one_line_per_request_and_never_the_text(caplog):
    with client_for(full_backends()) as client:
        caplog.set_level(logging.INFO, logger="app.access")
        response = client.post("/v1/predict", json={"text": SECRET})
    lines = [r for r in caplog.records if r.name == "app.access"]
    assert len(lines) == 1
    line = lines[0]
    assert (line.method, line.path, line.status) == ("POST", "/v1/predict", 200)
    assert line.getMessage().startswith("POST /v1/predict 200 ")      # readable in the text format too
    assert line.request_id == response.headers["X-Request-ID"] and line.duration_ms >= 0
    assert SECRET not in caplog.text


def test_unexpected_error_gives_500_with_request_id_and_one_logged_traceback(caplog):
    def broken():
        raise RuntimeError("secret detail")

    app = create_app(EmotionPredictor({}, MODES, lambda t: t.strip()))
    app.dependency_overrides[get_predictor] = broken
    with TestClient(app) as client:
        caplog.set_level(logging.INFO, logger="app.access")
        response = client.get("/v1/model-info")
    assert response.status_code == 500 and "secret detail" not in response.text
    assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
    assert sum(1 for r in caplog.records if r.exc_info) == 1


def test_large_responses_are_gzipped_and_small_ones_are_not():
    with client_for(full_backends()) as client:
        batch = client.post("/v1/predict/batch", json={"texts": ["متن شماره %d" % i for i in range(32)]})
        assert batch.status_code == 200 and batch.headers["content-encoding"] == "gzip"
        assert len(batch.json()["predictions"]) == 32
        assert "content-encoding" not in client.get("/health").headers
