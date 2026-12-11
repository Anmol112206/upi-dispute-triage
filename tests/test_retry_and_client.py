"""Unit tests for bounded jittered retry engine and Gemini error classification."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from google.genai import _transformers, types
from google.genai import errors as genai_errors

from upi_triage.core.config import Settings
from upi_triage.core.errors import (
    PermanentProviderError,
    TransientProviderError,
    UpstreamTimeoutError,
)
from upi_triage.llm.client import (
    GeminiClient,
    build_thinking_config,
    classify_provider_exception,
    to_gemini_response_schema,
)
from upi_triage.llm.retry import compute_backoff_delay, run_with_retry
from upi_triage.schemas.triage import DisputeTriageResult


def test_backoff_delay_respects_bounds() -> None:
    for attempt in range(5):
        delay = compute_backoff_delay(attempt, base_delay=0.5, max_delay=4.0)
        cap = min(4.0, 0.5 * (2**attempt))
        assert 0.0 <= delay <= cap


def test_classify_provider_exception_maps_transient_permanent_and_timeout() -> None:
    assert isinstance(
        classify_provider_exception(httpx.ReadTimeout("read timed out")),
        UpstreamTimeoutError,
    )

    err_429 = classify_provider_exception(
        genai_errors.APIError(429, {"error": {"message": "rate limit"}})
    )
    assert isinstance(err_429, TransientProviderError)
    assert getattr(err_429, "upstream_status", None) == 429

    err_503 = classify_provider_exception(
        genai_errors.APIError(503, {"error": {"message": "unavailable"}})
    )
    assert isinstance(err_503, TransientProviderError)

    for code in (400, 401, 403, 404):
        err = classify_provider_exception(
            genai_errors.APIError(code, {"error": {"message": "bad request"}})
        )
        assert isinstance(err, PermanentProviderError)


async def test_run_with_retry_retries_transient_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def flaky_op() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TransientProviderError("overloaded")
        return "ok"

    result = await run_with_retry(flaky_op, max_retries=2, sleep_fn=fake_sleep)
    assert result == "ok"
    assert calls == 3
    assert len(sleeps) == 2


async def test_run_with_retry_never_retries_permanent_or_cancellation() -> None:
    perm_calls = 0

    async def permanent_op() -> str:
        nonlocal perm_calls
        perm_calls += 1
        raise PermanentProviderError("invalid api key")

    with pytest.raises(PermanentProviderError):
        await run_with_retry(permanent_op, max_retries=2)
    assert perm_calls == 1

    cancel_calls = 0

    async def cancelled_op() -> str:
        nonlocal cancel_calls
        cancel_calls += 1
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await run_with_retry(cancelled_op, max_retries=2)
    assert cancel_calls == 1


def test_to_gemini_response_schema_strips_exclusive_bounds_and_additional_properties() -> None:
    sanitized = to_gemini_response_schema(DisputeTriageResult)
    assert "additionalProperties" not in sanitized
    amount_any_of = sanitized["properties"]["amount_inr"]["anyOf"]
    assert all("exclusiveMinimum" not in item for item in amount_any_of)
    assert any(item.get("minimum") == 0 for item in amount_any_of)

    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=sanitized,
    )
    converted = _transformers.t_schema(None, cfg.response_schema)
    assert converted is not None
    assert converted.properties["amount_inr"].minimum == 0.0


def test_build_thinking_config_and_client_tier_resolution() -> None:
    # Gemini 2.5 uses thinking_budget
    cfg_t1 = build_thinking_config("gemini-2.5-flash-lite", 0)
    assert cfg_t1 is not None
    assert cfg_t1.thinking_budget == 0

    cfg_t2 = build_thinking_config("gemini-2.5-pro", 512)
    assert cfg_t2 is not None
    assert cfg_t2.thinking_budget == 512

    # Gemini 2.5 Pro rejects thinking_budget=0; guard safely returns None
    assert build_thinking_config("gemini-2.5-pro", 0) is None
    assert build_thinking_config("gemini-2.5-flash", None) is None
    assert build_thinking_config("gemini-2.5-flash", -1) is None

    # Gemini 3+ / 4+ uses thinking_level instead of thinking_budget
    cfg_35_flash = build_thinking_config("gemini-3.5-flash-lite", 0)
    assert cfg_35_flash is not None
    assert cfg_35_flash.thinking_budget is None
    assert str(cfg_35_flash.thinking_level).endswith("MINIMAL")

    cfg_31_pro = build_thinking_config("gemini-3.1-pro-preview", 0)
    assert cfg_31_pro is not None
    assert str(cfg_31_pro.thinking_level).endswith("LOW")

    cfg_38_med = build_thinking_config("gemini-3.8-flash", 1024)
    assert cfg_38_med is not None
    assert str(cfg_38_med.thinking_level).endswith("MEDIUM")

    # Non-thinking / unknown models omit thinking_config
    assert build_thinking_config("gemini-flash-latest", 0) is None

    settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        database_url="sqlite+aiosqlite:///:memory:",
        tier1_model="gemini-3.5-flash-lite",
        tier2_model="gemini-2.5-pro",
        tier1_thinking_budget=0,
        tier2_thinking_budget=256,
    )
    client = GeminiClient(settings)
    t1_tc = client._thinking_config_for_extract_model("gemini-3.5-flash-lite")
    t2_tc = client._thinking_config_for_extract_model("gemini-2.5-pro")
    assert t1_tc is not None and str(t1_tc.thinking_level).endswith("MINIMAL")
    assert t2_tc is not None and t2_tc.thinking_budget == 256
