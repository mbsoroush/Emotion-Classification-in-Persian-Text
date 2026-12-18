"""File-upload tests (HTTP level)."""
import logging

from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings, get_settings
from app.core import EmotionPredictor
from tests.fakes import FakeBackend
from tests.test_api import LABELS, MODES, client_for, full_backends
from tests.test_ops import metric

SECRET = "این-متن-نباید-در-لاگ-باشد"


def upload(client, content, name="texts.csv", mode="fast", output="json"):
    return client.post("/v1/predict/file", params={"output": output}, data={"mode": mode},
                       files={"file": (name, content.encode("utf-8"), "text/plain")})


def make_predictor(fabert=None):
    return EmotionPredictor({"fabert": fabert or FakeBackend(LABELS, "HAPPY")}, MODES, lambda t: t.strip())


def app_with_limits(monkeypatch, predictor=None, **limits):
    settings = Settings(_env_file=None, **limits)
    monkeypatch.setattr(main, "get_settings", lambda: settings)               # read by create_app (middleware)
    app = main.create_app(predictor or make_predictor())
    app.dependency_overrides[get_settings] = lambda: settings                 # read by the endpoint
    return TestClient(app)


def test_csv_upload_returns_one_prediction_per_usable_row_and_lists_skipped_rows():
    with client_for(full_backends()) as client:
        response = upload(client, "text\nسلام\n\nخداحافظ\n")
    body = response.json()
    assert response.status_code == 200 and body["rows_read"] == 3
    assert [p["row"] for p in body["predictions"]] == [1, 3] and body["predictions"][0]["label"] == "HAPPY"
    assert body["skipped"] == [{"row": 2, "reason": "empty"}]


def test_txt_upload_uses_line_numbers_and_gives_warnings():
    with client_for(full_backends()) as client:
        body = upload(client, "سلام\nI am happy\n", name="texts.txt").json()
    assert [p["row"] for p in body["predictions"]] == [1, 2] and body["predictions"][1]["warnings"] == ["not_persian"]


def test_csv_download():
    with client_for(full_backends()) as client:
        response = upload(client, "text\nسلام\n=1+1\n", output="csv")
    assert response.headers["content-type"].startswith("text/csv")
    assert 'attachment; filename="emotions.csv"' in response.headers["content-disposition"]
    lines = response.content.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("row,text,label") and lines[2].startswith("2,'=1+1,")


def test_long_files_are_processed_in_chunks_of_32():
    fabert = FakeBackend(LABELS, "HAPPY")
    with TestClient(main.create_app(make_predictor(fabert))) as client:
        body = upload(client, "text\n" + "سلام\n" * 70).json()
    assert len(body["predictions"]) == 70 and [len(call) for call in fabert.calls] == [32, 32, 6]


def test_file_problems_use_the_common_error_format():
    with client_for(full_backends()) as client:
        cases = [(upload(client, "x", name="notes.pdf"), 415, "unsupported_file_type"),
                 (upload(client, "id\n1\n"), 422, "missing_text_column"),
                 (upload(client, "text\n\n\n"), 422, "no_texts"),
                 (upload(client, "text\nسلام\n", mode="turbo"), 422, "validation_error")]
        for response, status, code in cases:
            assert response.status_code == status and response.json()["error"]["code"] == code


def test_the_row_limit(monkeypatch):
    with app_with_limits(monkeypatch, upload_max_rows=3) as client:
        response = upload(client, "text\n" + "سلام\n" * 4)
    assert response.status_code == 422 and response.json()["error"]["code"] == "too_many_rows"


def test_the_size_limit_is_enforced_after_reading_and_from_the_content_length_header(monkeypatch):
    with app_with_limits(monkeypatch, upload_max_bytes=1000) as client:
        small = upload(client, "text\n" + "سلام\n" * 400)                    # about 3 KB: read, then rejected
        large = upload(client, "text\n" + "سلام\n" * 5000)                   # about 40 KB: rejected before reading
    for response in (small, large):
        assert response.status_code == 413 and response.json()["error"]["code"] == "file_too_large"


def test_unavailable_mode_gives_503():
    with TestClient(main.create_app(make_predictor())) as client:
        response = upload(client, "text\nسلام\n", mode="accurate")
    assert response.status_code == 503 and response.json()["error"]["code"] == "mode_not_available"


def test_texts_are_never_logged_and_predictions_are_counted(caplog):
    with client_for(full_backends()) as client:
        caplog.set_level(logging.DEBUG)
        upload(client, f"text\n{SECRET}\nسلام\n")
        body = client.get("/metrics").text
    assert SECRET not in caplog.text and SECRET not in body
    assert metric(body, "emotion_predictions_total", mode="fast", label="HAPPY") == 2.0


def test_the_endpoint_exists_only_under_v1():
    with client_for(full_backends()) as client:
        paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/predict/file" in paths and "/predict/file" not in paths
