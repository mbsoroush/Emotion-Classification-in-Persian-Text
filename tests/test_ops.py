"""Operations tests: probes, metrics and version information."""
import logging

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.core import EmotionPredictor
from app.main import create_app
from app.middleware import known_paths
from tests.test_api import MODES, client_for, full_backends

SECRET = "این-متن-نباید-در-متریک-باشد"


def metric(body: str, name: str, **labels) -> float:
    """Value of one metric line, found by name and labels (the label order in the text is not important)."""
    for line in body.splitlines():
        if line.startswith(name + "{") and all(f'{key}="{value}"' in line for key, value in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} {labels} not found")


def test_livez_is_ok_without_models_but_readyz_and_health_are_not():
    with client_for({}) as client:
        assert client.get("/livez").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.get("/health").status_code == 503


def test_readyz_and_health_are_ok_with_models():
    with client_for(full_backends()) as client:
        for path in ("/readyz", "/health"):
            response = client.get(path)
            assert response.status_code == 200 and response.json()["available_modes"] == ["fast", "accurate"]


def test_metrics_count_requests_and_predictions_without_any_text():
    with client_for(full_backends()) as client:
        client.post("/v1/predict", json={"text": SECRET})
        client.post("/v1/predict/batch", json={"texts": ["الف", "ب", "ج"]})
        client.post("/v1/predict", json={"text": "   "})                      # rejected with 422
        body = client.get("/metrics").text
    assert metric(body, "http_requests_total", method="POST", route="/v1/predict", status="200") == 1.0
    assert metric(body, "http_requests_total", method="POST", route="/v1/predict", status="422") == 1.0
    assert metric(body, "http_requests_total", method="POST", route="/v1/predict/batch", status="200") == 1.0
    assert metric(body, "emotion_predictions_total", mode="fast", label="HAPPY") == 4.0
    assert SECRET not in body


def test_unknown_paths_share_one_label():
    with client_for(full_backends()) as client:
        client.get("/no-such-page-1")
        client.get("/no-such-page-2")
        body = client.get("/metrics").text
    assert metric(body, "http_requests_total", method="GET", route="unmatched", status="404") == 2.0
    assert "no-such-page" not in body


def test_model_info_and_app_info_show_the_version():
    app = create_app(EmotionPredictor(full_backends(), MODES, lambda t: t.strip()))
    app.dependency_overrides[get_settings] = lambda: Settings(git_commit="abc1234", _env_file=None)
    with TestClient(app) as client:
        info = client.get("/v1/model-info").json()
        assert info["git_commit"] == "abc1234" and "app_version" in info and info["started_at"].endswith("+00:00")
        assert "app_info{" in client.get("/metrics").text


def test_probes_and_scrapes_do_not_fill_the_access_log(caplog):
    with client_for(full_backends()) as client:
        caplog.set_level(logging.INFO, logger="app.access")
        for path in ("/livez", "/readyz", "/health", "/metrics"):
            client.get(path)
        client.get("/v1/model-info")
    assert [r.path for r in caplog.records if r.name == "app.access"] == ["/v1/model-info"]


def test_known_paths_cover_the_api_the_hidden_routes_and_the_docs():
    paths = known_paths(create_app(EmotionPredictor({}, MODES, lambda t: t.strip())))
    assert {"/v1/predict", "/v1/predict/batch", "/v1/model-info", "/predict", "/livez", "/readyz", "/health",
            "/metrics", "/", "/docs", "/openapi.json"} <= paths
    assert "/static" not in paths and "/nope" not in paths
