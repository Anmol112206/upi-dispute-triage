"""Unit tests for Self-Refine repair loop and FrugalGPT cascade pipeline."""

from __future__ import annotations

import json

import pytest
from tests.conftest import FakeLLMClient

from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.config import Settings
from upi_triage.core.errors import InvalidModelOutputError, TransientProviderError
from upi_triage.llm.pipeline import LLMResponse, TriagePipeline, calculate_cost_inr


def _valid_json_dict(
    *,
    amount_inr: float = 6500.0,
    escalate: bool = True,
    quote: str = "Paid Rs 6500 UTR 412345678901",
) -> dict:
    return {
        "category": "UPI_DEBIT_NOT_CREDITED",
        "priority": "HIGH",
        "sentiment": "URGENT",
        "amount_inr": amount_inr,
        "utr_number": "412345678901",
        "order_id": "ORD-12",
        "merchant_vpa": "shop@okicici",
        "requires_human_escalation": escalate,
        "evidence_quote": quote,
        "summary": "Customer debited Rs 6500 with UTR 412345678901.",
    }


def test_calculate_cost_inr_accounts_for_cached_tokens() -> None:
    cost_uncached = calculate_cost_inr(
        "gemini-2.5-flash-lite", 1_000_000, 0, 0, usd_to_inr=85.0
    )
    cost_cached = calculate_cost_inr(
        "gemini-2.5-flash-lite", 1_000_000, 800_000, 0, usd_to_inr=85.0
    )
    assert cost_cached < cost_uncached
    assert cost_uncached == pytest.approx(8.5, rel=1e-4)


async def test_pipeline_self_refine_recovers_on_single_repair_turn(
    test_settings: Settings,
) -> None:
    source_text = "Paid Rs 6500 UTR 412345678901 to shop@okicici order ORD-12, failed."
    bad_first = json.dumps(_valid_json_dict(amount_inr=6500.0, escalate=False))
    repaired = json.dumps(_valid_json_dict(amount_inr=6500.0, escalate=True))

    client = FakeLLMClient(
        json_responses=[
            LLMResponse(
                text=bad_first,
                finish_reason="STOP",
                input_tokens=1000,
                cached_tokens=800,
                output_tokens=120,
                model=test_settings.tier1_model,
            ),
            LLMResponse(
                text=repaired,
                finish_reason="STOP",
                input_tokens=1200,
                cached_tokens=800,
                output_tokens=125,
                model=test_settings.tier1_model,
            ),
        ]
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=4)
    pipeline = TriagePipeline(client=client, settings=test_settings, admission_gate=gate)

    out = await pipeline.extract(text=source_text)
    assert out.escalated is False
    assert out.repair_attempts == 1
    assert out.initial_model == test_settings.tier1_model
    assert out.final_model == test_settings.tier1_model
    assert out.result.requires_human_escalation is True
    assert out.input_tokens == 2200
    assert out.cached_tokens == 1600
    assert len(client.json_calls) == 2
    assert "validation_errors" in client.json_calls[1]["user_prompt"]


async def test_pipeline_frugalgpt_escalates_to_tier2_when_repair_or_finish_reason_fails(
    test_settings: Settings,
) -> None:
    source_text = "Paid Rs 6500 UTR 412345678901 to shop@okicici order ORD-12, failed."
    # First Tier 1 fails grounding, repair Tier 1 also fails grounding -> escalates to Tier 2
    bad_quote = json.dumps(_valid_json_dict(quote="Hallucinated text not in source"))
    tier2_ok = json.dumps(_valid_json_dict(quote="Paid Rs 6500 UTR 412345678901"))

    client = FakeLLMClient(
        json_responses=[
            LLMResponse(bad_quote, "STOP", 500, 400, 80, test_settings.tier1_model),
            LLMResponse(bad_quote, "STOP", 600, 400, 80, test_settings.tier1_model),
            LLMResponse(tier2_ok, "STOP", 500, 0, 90, test_settings.tier2_model),
        ]
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=4)
    pipeline = TriagePipeline(client=client, settings=test_settings, admission_gate=gate)

    out = await pipeline.extract(text=source_text)
    assert out.escalated is True
    assert out.repair_attempts == 1
    assert out.initial_model == test_settings.tier1_model
    assert out.final_model == test_settings.tier2_model
    assert out.grounding_passed is True
    assert len(client.json_calls) == 3
    assert client.json_calls[2]["model"] == test_settings.tier2_model


async def test_pipeline_raises_invalid_model_output_if_tier2_also_invalid(
    test_settings: Settings,
) -> None:
    source_text = "Paid Rs 6500 UTR 412345678901 to shop@okicici order ORD-12, failed."
    bad = json.dumps(_valid_json_dict(quote="Fabricated quote"))
    client = FakeLLMClient(
        json_responses=[
            LLMResponse(bad, "STOP", 500, 0, 50, test_settings.tier1_model),
            LLMResponse(bad, "STOP", 500, 0, 50, test_settings.tier1_model),
            LLMResponse(bad, "STOP", 500, 0, 50, test_settings.tier2_model),
        ]
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=4)
    pipeline = TriagePipeline(client=client, settings=test_settings, admission_gate=gate)

    with pytest.raises(InvalidModelOutputError):
        await pipeline.extract(text=source_text)


async def test_pipeline_honors_env_settings_for_prompt_pricing_and_threshold() -> None:
    custom_settings = Settings(
        _env_file=None,
        gemini_api_key="test-key",
        database_url="sqlite+aiosqlite:///:memory:",
        tier1_model="custom-small-model",
        tier2_model="custom-pro-model",
        prompt_version="v2.1-custom",
        high_value_escalation_inr=2000.0,
        usd_to_inr=100.0,
        tier1_input_usd_per_1m=1.0,
        tier1_cached_usd_per_1m=0.25,
        tier1_output_usd_per_1m=2.0,
    )
    source_text = "Paid Rs 2500 UTR 412345678901 to shop@okicici order ORD-12, failed."
    quote = "Paid Rs 2500 UTR 412345678901"
    bad_first = json.dumps(
        _valid_json_dict(amount_inr=2500.0, escalate=False, quote=quote)
    )
    repaired = json.dumps(
        _valid_json_dict(amount_inr=2500.0, escalate=True, quote=quote)
    )
    client = FakeLLMClient(
        json_responses=[
            LLMResponse(bad_first, "STOP", 1_000_000, 0, 0, "custom-small-model"),
            LLMResponse(repaired, "STOP", 0, 0, 500_000, "custom-small-model"),
        ]
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=4)
    pipeline = TriagePipeline(client=client, settings=custom_settings, admission_gate=gate)

    out = await pipeline.extract(text=source_text)
    assert out.prompt_version == "v2.1-custom"
    assert out.repair_attempts == 1
    assert out.escalated is False
    # 1M * $1.0 * 100 INR + 0.5M * $2.0 * 100 INR = 100 + 100 = 200 INR
    assert out.cost_inr == pytest.approx(200.0, rel=1e-4)


async def test_pipeline_throttles_aimd_only_once_across_retries(
    test_settings: Settings,
) -> None:
    err_503 = TransientProviderError("overloaded")
    err_503.upstream_status = 503  # type: ignore[attr-defined]

    client = FakeLLMClient(json_responses=[err_503, err_503, err_503])
    gate = AdaptiveAdmissionController(
        tpm_budget=100_000,
        initial_concurrency=6,
        min_concurrency=2,
        max_concurrency=16,
    )
    pipeline = TriagePipeline(client=client, settings=test_settings, admission_gate=gate)

    with pytest.raises(TransientProviderError):
        await pipeline.extract(text="Paid Rs 1500 via UPI UTR 412345678901 failed.")

    # 3 attempts (initial + 2 retries) must halve AIMD only once: 6 -> 3 (not 6 -> 3 -> 2)
    assert len(client.json_calls) == 3
    assert gate.concurrency_limit == 3
