"""Unit tests for Settings normalization, secret validation, and JSON logging."""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from upi_triage.core.config import Settings
from upi_triage.core.logging import JsonFormatter, request_id_ctx
from upi_triage.main import create_app


def test_settings_normalizes_postgres_urls() -> None:
    s1 = Settings(
        _env_file=None,
        gemini_api_key="secret-key",
        database_url="postgres://user:pass@host:5432/db",
    )
    s2 = Settings(
        _env_file=None,
        gemini_api_key="secret-key",
        database_url="postgresql://user:pass@host:5432/db",
    )
    assert s1.get_database_url() == "postgresql+asyncpg://user:pass@host:5432/db"
    assert s2.get_database_url() == "postgresql+asyncpg://user:pass@host:5432/db"
    # SecretStr masks repr/str
    assert "secret-key" not in repr(s1.gemini_api_key)


def test_settings_fail_fast_on_empty_or_missing_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_api_key="   ", database_url="postgresql://u:p@h/d")


def test_json_formatter_outputs_single_line_json_with_request_id() -> None:
    formatter = JsonFormatter()
    token = request_id_ctx.set("req-abc-123")
    try:
        record = logging.LogRecord(
            name="upi_triage.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Test structured log",
            args=(),
            exc_info=None,
        )
        record.event = "unit_test"
        formatted = formatter.format(record)
    finally:
        request_id_ctx.reset(token)

    assert "\n" not in formatted
    parsed = json.loads(formatted)
    assert parsed["level"] == "INFO"
    assert parsed["request_id"] == "req-abc-123"
    assert parsed["event"] == "unit_test"
    assert parsed["message"] == "Test structured log"


def test_production_mode_disables_openapi_docs() -> None:
    prod_settings = Settings(
        _env_file=None,
        app_env="production",
        gemini_api_key="secret",
        database_url="sqlite+aiosqlite:///:memory:",
    )
    app = create_app(prod_settings)
    assert app.docs_url is None
    assert app.redoc_url is None
    assert app.openapi_url is None


def test_env_example_loads_cleanly_and_covers_all_settings_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    env_example = Path(".env.example")
    assert env_example.exists()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # Every non-comment key in .env.example must map to a Settings field
    keys = []
    for line in env_example.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            keys.append(stripped.split("=", 1)[0].strip().lower())

    assert set(keys) == set(Settings.model_fields.keys())
    loaded = Settings(_env_file=env_example)
    assert loaded.app_env == "development"
    assert loaded.tpm_budget == 250_000
    assert loaded.initial_concurrency == 6
    assert loaded.min_concurrency == 2
    assert loaded.max_concurrency == 16
    assert loaded.admission_wait_timeout_s == 5.0
    assert loaded.aimd_success_threshold == 10

