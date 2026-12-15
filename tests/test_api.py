"""HTTP tests with a fake predictor. They need fastapi and httpx but no torch and no model weights."""
from app.core import EmotionPredictor
from app.dependencies import get_predictor
from app.main import create_app
from fastapi.testclient import TestClient

from tests.fakes import FakeBackend

LABELS = ["ANGRY", "FEAR", "HAPPY", "HATE", "OTHER", "SAD", "SURPRISE"]
MODES = {"fast": ["fabert"], "accurate": ["fabert", "tooka_large"]}


def client_for(backends):
    predictor = EmotionPredictor(backends, MODES, lambda t: t.strip(), metrics={"fast": {"test_macro_f1": 0.7}})
    return TestClient(create_app(predictor))      # use as a context manager so that the start-up code runs


def full_backends():
    return {"fabert": FakeBackend(LABELS, "HAPPY"), "tooka_large": FakeBackend(LABELS, "HAPPY")}


def test_health_ok():
    with client_for(full_backends()) as client:
        response = client.get("/health")
        assert response.status_code == 200 and response.json()["available_modes"] == ["fast", "accurate"]


def test_health_reports_missing_models():
    with client_for({}) as client:
        response = client.get("/health")
        assert response.status_code == 503 and response.json()["status"] == "no_models"


def test_predict_returns_label_probabilities_and_latency():
    with client_for(full_backends()) as client:
        body = client.post("/v1/predict", json={"text": "امروز خیلی خوشحالم", "mode": "fast"}).json()
        assert body["label"] == "HAPPY" and set(body["probabilities"]) == set(LABELS)
        assert 0 < body["confidence"] <= 1 and body["latency_ms"] >= 0 and body["mode"] == "fast"


def test_default_mode_is_fast():
    with client_for(full_backends()) as client:
        assert client.post("/v1/predict", json={"text": "سلام"}).json()["mode"] == "fast"


def test_blank_text_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/v1/predict", json={"text": "   "}).status_code == 422


def test_overlong_text_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/v1/predict", json={"text": "الف" * 2001}).status_code == 422


def test_unknown_mode_is_rejected():
    with client_for(full_backends()) as client:
        assert client.post("/v1/predict", json={"text": "سلام", "mode": "turbo"}).status_code == 422


def test_unavailable_mode_gives_503():
    with client_for({"fabert": FakeBackend(LABELS, "HAPPY")}) as client:
        response = client.post("/v1/predict", json={"text": "سلام", "mode": "accurate"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "mode_not_available"


def test_batch_endpoint():
    with client_for(full_backends()) as client:
        body = client.post("/v1/predict/batch", json={"texts": ["سلام", "خداحافظ"], "mode": "fast"}).json()
        assert len(body["predictions"]) == 2 and body["mode"] == "fast"


def test_batch_limits():
    with client_for(full_backends()) as client:
        assert client.post("/v1/predict/batch", json={"texts": []}).status_code == 422
        assert client.post("/v1/predict/batch", json={"texts": ["الف"] * 33}).status_code == 422


def test_model_info_lists_modes_labels_and_metrics():
    with client_for(full_backends()) as client:
        info = client.get("/v1/model-info").json()
        assert info["labels"] == LABELS and info["modes"]["accurate"]["available"] is True
        assert info["test_metrics"]["fast"]["test_macro_f1"] == 0.7


def test_web_page_is_served():
    with client_for(full_backends()) as client:
        response = client.get("/")
        assert response.status_code == 200 and 'dir="rtl"' in response.text
        assert client.get("/static/app.js").status_code == 200


def test_predictor_dependency_can_be_overridden():
    app = create_app(EmotionPredictor({}, MODES, lambda t: t.strip()))        # no models: /health would be 503
    app.dependency_overrides[get_predictor] = lambda: EmotionPredictor(full_backends(), MODES, lambda t: t.strip())
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_old_paths_still_work_but_are_deprecated():
    with client_for(full_backends()) as client:
        assert client.post("/predict", json={"text": "سلام"}).status_code == 200
        assert client.get("/model-info").status_code == 200
        schema = client.get("/openapi.json").json()
        assert schema["paths"]["/predict"]["post"]["deprecated"] is True
        assert "deprecated" not in schema["paths"]["/v1/predict"]["post"]


def test_validation_error_has_the_common_format_and_does_not_echo_the_text():
    with client_for(full_backends()) as client:
        response = client.post("/v1/predict", json={"text": "الف" * 2001})
        error = response.json()["error"]
        assert response.status_code == 422 and error["code"] == "validation_error" and error["fields"][0]["where"] == "body.text"
        assert "الف" * 10 not in response.text


def test_text_empty_after_preprocessing_gives_422():
    predictor = EmotionPredictor(full_backends(), MODES, lambda t: "")
    with TestClient(create_app(predictor)) as client:
        response = client.post("/v1/predict", json={"text": "https://example.com"})
        assert response.status_code == 422 and response.json()["error"]["code"] == "empty_after_preprocessing"


def test_unknown_path_uses_the_common_format():
    with client_for(full_backends()) as client:
        response = client.get("/v1/nope")
        assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


def test_unexpected_error_gives_500_without_details():
    def broken():
        raise RuntimeError("secret detail")

    app = create_app(EmotionPredictor({}, MODES, lambda t: t.strip()))
    app.dependency_overrides[get_predictor] = broken
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/v1/model-info")
        assert response.status_code == 500 and response.json()["error"]["code"] == "internal_error"
        assert "secret detail" not in response.text
