"""API documentation and input-warning tests (HTTP level)."""
from fastapi.testclient import TestClient

from app.core import EmotionPredictor
from app.main import create_app
from tests.fakes import FakeBackend, LongTextBackend
from tests.test_api import LABELS, MODES, client_for, full_backends
from tests.test_ops import metric


def get_schema():
    with client_for(full_backends()) as client:
        return client.get("/openapi.json").json()


def test_docs_pages_load():
    with client_for(full_backends()) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_api_metadata_and_tags():
    schema = get_schema()
    assert schema["info"]["license"]["name"] == "AGPL-3.0" and "contact" in schema["info"]
    tags = {tag["name"]: tag.get("description") for tag in schema["tags"]}
    assert tags["prediction"] and tags["service"]


def test_examples_are_in_the_schema():
    schemas = get_schema()["components"]["schemas"]
    assert schemas["PredictRequest"]["examples"][0]["text"]
    assert schemas["PredictResponse"]["examples"][0]["label"] == "HAPPY"


def test_error_responses_are_documented_with_the_real_error_model():
    operation = get_schema()["paths"]["/v1/predict"]["post"]
    for status in ("422", "503"):
        assert operation["responses"][status]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")


def test_warning_codes_are_listed_in_the_schema():
    prediction = get_schema()["components"]["schemas"]["Prediction"]
    assert prediction["properties"]["warnings"]["items"]["enum"] == ["not_persian", "truncated"]


def test_english_text_gets_a_warning_and_is_still_classified():
    with client_for(full_backends()) as client:
        body = client.post("/v1/predict", json={"text": "I am very happy today"}).json()
        assert body["label"] == "HAPPY" and body["warnings"] == ["not_persian"]
        assert client.post("/v1/predict", json={"text": "امروز خیلی خوشحالم"}).json()["warnings"] == []


def test_truncation_notice_reaches_the_response_and_the_metrics():
    predictor = EmotionPredictor({"fabert": LongTextBackend(LABELS, "HAPPY")}, MODES, lambda t: t.strip())
    with TestClient(create_app(predictor)) as client:
        assert client.post("/v1/predict", json={"text": "امروز خیلی خوشحالم"}).json()["warnings"] == ["truncated"]
        assert metric(client.get("/metrics").text, "emotion_input_warnings_total", code="truncated") == 1.0
