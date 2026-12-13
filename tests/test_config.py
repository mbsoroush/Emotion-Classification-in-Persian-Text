"""Settings tests: they need pydantic-settings but no torch and no model weights."""
import pytest
from pydantic import ValidationError

from app.config import Settings

NAMES = ("MODELS_DIR", "MAX_LEN", "LOG_LEVEL")


def clean_env(monkeypatch):
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)


def test_defaults(monkeypatch):
    clean_env(monkeypatch)
    settings = Settings(_env_file=None)          # _env_file=None: ignore a .env file on this machine
    assert (settings.models_dir, settings.max_len, settings.log_level) == ("models", 128, "INFO")


def test_environment_overrides_defaults(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("MODELS_DIR", "/models")
    monkeypatch.setenv("MAX_LEN", "64")
    settings = Settings(_env_file=None)
    assert settings.models_dir == "/models" and settings.max_len == 64


def test_wrong_values_fail_at_start_up(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("MAX_LEN", "abc")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("MAX_LEN", "128")
    monkeypatch.setenv("LOG_LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
