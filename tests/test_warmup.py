"""Warm-up tests: the first real request must not pay the models' one-time start-up cost."""
import logging

from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.core import EmotionPredictor
from tests.fakes import FakeBackend
from tests.test_api import LABELS, MODES


class BrokenBackend(FakeBackend):
    def predict_proba(self, texts):
        raise RuntimeError("model is broken")


def make_predictor(**backends):
    return EmotionPredictor(backends, MODES, lambda t: t.strip())


def test_warm_up_runs_one_prediction_per_available_mode():
    fabert, tooka = FakeBackend(LABELS, "HAPPY"), FakeBackend(LABELS, "SAD")
    seconds = make_predictor(fabert=fabert, tooka_large=tooka).warm_up()
    assert seconds >= 0 and len(fabert.calls) == 2 and len(tooka.calls) == 1       # fabert: fast + accurate, tooka: accurate


def test_warm_up_skips_modes_that_are_not_available():
    fabert = FakeBackend(LABELS, "HAPPY")
    make_predictor(fabert=fabert).warm_up()
    assert len(fabert.calls) == 1                                                     # only the fast mode


def test_the_app_warms_up_the_models_it_loads(monkeypatch):
    fabert = FakeBackend(LABELS, "HAPPY")
    monkeypatch.setattr(main, "load_default_predictor", lambda *args, **kwargs: make_predictor(fabert=fabert))
    with TestClient(main.create_app()) as client:
        assert len(fabert.calls) == 1 and client.get("/readyz").status_code == 200


def test_warm_up_can_be_switched_off(monkeypatch):
    fabert = FakeBackend(LABELS, "HAPPY")
    monkeypatch.setattr(main, "load_default_predictor", lambda *args, **kwargs: make_predictor(fabert=fabert))
    monkeypatch.setattr(main, "get_settings", lambda: Settings(warm_up=False, _env_file=None))
    with TestClient(main.create_app()):
        assert fabert.calls == []


def test_an_injected_predictor_is_not_warmed_up():
    fabert = FakeBackend(LABELS, "HAPPY")
    with TestClient(main.create_app(make_predictor(fabert=fabert))):
        assert fabert.calls == []


def test_a_failed_warm_up_does_not_stop_the_service(monkeypatch, caplog):
    monkeypatch.setattr(main, "load_default_predictor",
                        lambda *args, **kwargs: make_predictor(fabert=BrokenBackend(LABELS, "HAPPY")))
    with TestClient(main.create_app()) as client:
        caplog.set_level(logging.INFO, logger="app")
        assert client.get("/livez").status_code == 200
    assert any("warm-up failed" in record.getMessage() for record in caplog.records)


def test_warm_up_setting(monkeypatch):
    monkeypatch.delenv("WARM_UP", raising=False)
    assert Settings(_env_file=None).warm_up is True
    monkeypatch.setenv("WARM_UP", "false")
    assert Settings(_env_file=None).warm_up is False
