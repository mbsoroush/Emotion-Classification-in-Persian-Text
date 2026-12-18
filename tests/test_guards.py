"""Input-guard tests: pure Python, no web framework and no model weights."""
from app import guards
from app.core import EmotionPredictor
from tests.fakes import FakeBackend, LongTextBackend

LABELS = ["ANGRY", "FEAR", "HAPPY", "HATE", "OTHER", "SAD", "SURPRISE"]
MODES = {"fast": ["fabert"], "accurate": ["fabert", "tooka_large"]}


def make_predictor(backends):
    return EmotionPredictor(backends, MODES, lambda t: t.strip(), max_len=128)


def test_persian_share():
    assert guards.persian_share("سلام دنیا") == 1.0
    assert guards.persian_share("hello") == 0.0
    assert guards.persian_share("😀 123") == 0.0                 # no letters at all
    assert 0.4 < guards.persian_share("سلام hello") < 0.5         # 4 of 9 letters


def test_input_warnings():
    assert guards.input_warnings("امروز خیلی خوشحالم") == []
    assert guards.input_warnings("I am happy") == ["not_persian"]
    assert guards.input_warnings("سلام", truncated=True) == ["truncated"]
    assert guards.input_warnings("hello", truncated=True) == ["not_persian", "truncated"]


def test_predictions_carry_the_language_warning():
    predictor = make_predictor({"fabert": FakeBackend(LABELS, "HAPPY")})
    persian, english = predictor.predict(["امروز خیلی خوشحالم", "I am happy"], "fast")
    assert persian["warnings"] == [] and english["warnings"] == ["not_persian"]


def test_truncation_is_reported_when_any_backend_of_the_mode_truncates():
    predictor = make_predictor({"fabert": FakeBackend(LABELS, "HAPPY"), "tooka_large": LongTextBackend(LABELS, "SAD")})
    assert predictor.predict(["سلام"], "fast")[0]["warnings"] == []
    assert predictor.predict(["سلام"], "accurate")[0]["warnings"] == ["truncated"]
