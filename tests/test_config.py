from pathlib import Path

import pytest
from pydantic import ValidationError

from sentinelml.config import Environment, LogLevel, Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ignore the developer's own .env file and SENTINELML_ variables."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(f"SENTINELML_{name.upper()}", raising=False)


def test_reads_values_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINELML_ENVIRONMENT", "test")
    monkeypatch.setenv("SENTINELML_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("SENTINELML_POSTGRES_PASSWORD", "dummy")

    settings = Settings()

    assert settings.environment is Environment.TEST
    assert settings.log_level is LogLevel.DEBUG


def test_missing_password_fails() -> None:
    with pytest.raises(ValidationError, match="postgres_password"):
        Settings()


@pytest.mark.parametrize(
    ("name", "value"), [("LOG_LEVEL", "LOUD"), ("POSTGRES_PORT", "70000"), ("ENVIRONMENT", "moon")]
)
def test_invalid_values_fail(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv("SENTINELML_POSTGRES_PASSWORD", "dummy")
    monkeypatch.setenv(f"SENTINELML_{name}", value)

    with pytest.raises(ValidationError, match=name.lower()):
        Settings()


def test_password_is_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINELML_POSTGRES_PASSWORD", "do-not-print-me")

    assert "do-not-print-me" not in repr(Settings())
