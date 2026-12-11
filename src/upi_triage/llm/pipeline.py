"""Self-Refine validation-guided repair loop and FrugalGPT confidence-gated cascade."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.config import Settings
from upi_triage.core.errors import InvalidModelOutputError
from upi_triage.core.verifier import verify_evidence_quote
from upi_triage.llm.retry import run_with_retry
from upi_triage.prompts.triage_v1 import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    build_repair_prompt,
    build_user_prompt,
)
from upi_triage.schemas.triage import DisputeTriageResult

logger = logging.getLogger("upi_triage.pipeline")

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.DOTALL)

# Approximate USD pricing per 1M tokens (input, cached_input, output)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-2.5-flash": (0.15, 0.0375, 0.60),
    "gemini-2.5-pro": (1.25, 0.3125, 10.00),
}
_DEFAULT_PRICING_USD_PER_1M = (0.15, 0.0375, 0.60)


@dataclass(slots=True)
class LLMResponse:
    """Normalized provider response payload and token accounting."""

    text: str
    finish_reason: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    model: str


class LLMProviderClient(Protocol):
    """Protocol implemented by GeminiClient and deterministic test doubles."""

    async def generate_json(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[DisputeTriageResult] | None = None,
    ) -> LLMResponse: ...


@dataclass(slots=True)
class TriagePipelineResult:
    """Validated triage result paired with FrugalGPT & Self-Refine telemetry."""

    result: DisputeTriageResult
    initial_model: str
    final_model: str
    escalated: bool
    repair_attempts: int
    grounding_passed: bool
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_inr: float
    latency_ms: int
    prompt_version: str = PROMPT_VERSION


def estimate_tokens(text: str) -> int:
    """Local heuristic token estimate (len(text) // 3) per PRD Section 4.2."""
    return max(1, len(text) // 3)


def calculate_cost_inr(
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    usd_to_inr: float = 85.0,
    pricing_usd_per_1m: tuple[float, float, float] | None = None,
) -> float:
    """Compute exact INR spend accounting for cached vs uncached input tokens."""
    in_price, cached_price, out_price = pricing_usd_per_1m or MODEL_PRICING_USD_PER_1M.get(
        model, _DEFAULT_PRICING_USD_PER_1M
    )
    uncached_input = max(0, input_tokens - cached_tokens)
    usd_cost = (
        (uncached_input * in_price)
        + (cached_tokens * cached_price)
        + (output_tokens * out_price)
    ) / 1_000_000.0
    return round(usd_cost * usd_to_inr, 6)


def _resolve_model_pricing(
    model: str, settings: Settings
) -> tuple[float, float, float] | None:
    if model == settings.tier1_model:
        return (
            settings.tier1_input_usd_per_1m,
            settings.tier1_cached_usd_per_1m,
            settings.tier1_output_usd_per_1m,
        )
    if model == settings.tier2_model:
        return (
            settings.tier2_input_usd_per_1m,
            settings.tier2_cached_usd_per_1m,
            settings.tier2_output_usd_per_1m,
        )
    return None


def _strip_json_fences(raw_text: str) -> str:
    return _JSON_FENCE_RE.sub("", raw_text.strip()).strip()


def _parse_and_validate(
    raw_text: str,
    source_text: str,
    high_value_threshold_inr: float = 5000.0,
) -> tuple[DisputeTriageResult | None, list[dict[str, Any]]]:
    """Parse JSON and validate against DisputeTriageResult + grounding verifier."""
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, [
            {
                "type": "json_invalid",
                "loc": ["__root__"],
                "msg": f"Invalid JSON syntax: {exc.msg} at line {exc.lineno} col {exc.colno}",
            }
        ]

    try:
        validated = DisputeTriageResult.model_validate(
            parsed,
            context={
                "source_text": source_text,
                "high_value_threshold_inr": high_value_threshold_inr,
            },
        )
        return validated, []
    except ValidationError as exc:
        return None, exc.errors()


class TriagePipeline:
    """Orchestrates Tier 1 extraction, Self-Refine repair, and FrugalGPT cascade."""

    def __init__(
        self,
        *,
        client: LLMProviderClient,
        settings: Settings,
        admission_gate: AdaptiveAdmissionController,
    ) -> None:
        self._client = client
        self._settings = settings
        self._admission_gate = admission_gate

    async def _invoke_model(
        self,
        *,
        model: str,
        user_prompt: str,
        est_tokens: int,
    ) -> LLMResponse:
        throttled_once = False

        async def _call() -> LLMResponse:
            nonlocal throttled_once
            async with self._admission_gate.acquire(est_tokens) as lease:
                try:
                    response = await self._client.generate_json(
                        model=model,
                        system_instruction=SYSTEM_INSTRUCTION,
                        user_prompt=user_prompt,
                        response_schema=DisputeTriageResult,
                    )
                except Exception as exc:
                    status_code = getattr(exc, "upstream_status", None)
                    if status_code in (429, 503) and not throttled_once:
                        throttled_once = True
                        lease.record_throttle()
                    raise
                lease.record_success()
                return response

        return await run_with_retry(
            _call,
            max_retries=self._settings.llm_max_retries,
            base_delay=self._settings.llm_retry_base_delay_s,
            max_delay=self._settings.llm_retry_max_delay_s,
        )

    async def extract(
        self,
        *,
        text: str,
        customer_tier: str = "standard",
        enable_repair: bool = True,
        enable_cascade: bool = True,
    ) -> TriagePipelineResult:
        """Run the full extraction pipeline and return validated result + telemetry."""
        start = time.perf_counter()
        initial_model = self._settings.tier1_model
        final_model = initial_model
        escalated = False
        repair_attempts = 0

        total_input_tokens = 0
        total_cached_tokens = 0
        total_output_tokens = 0
        total_cost_inr = 0.0

        def _accumulate(resp: LLMResponse) -> None:
            nonlocal total_input_tokens, total_cached_tokens, total_output_tokens, total_cost_inr
            total_input_tokens += resp.input_tokens
            total_cached_tokens += resp.cached_tokens
            total_output_tokens += resp.output_tokens
            total_cost_inr += calculate_cost_inr(
                resp.model,
                resp.input_tokens,
                resp.cached_tokens,
                resp.output_tokens,
                self._settings.usd_to_inr,
                pricing_usd_per_1m=_resolve_model_pricing(resp.model, self._settings),
            )

        user_prompt = build_user_prompt(text, customer_tier=customer_tier)
        est_tokens = estimate_tokens(SYSTEM_INSTRUCTION + user_prompt)
        threshold_inr = self._settings.high_value_escalation_inr

        # Stage 1: Tier 1 (Fast/Cheap model)
        tier1_resp = await self._invoke_model(
            model=initial_model,
            user_prompt=user_prompt,
            est_tokens=est_tokens,
        )
        _accumulate(tier1_resp)

        validated, errors = _parse_and_validate(
            tier1_resp.text, text, high_value_threshold_inr=threshold_inr
        )

        # Stage 2: Self-Refine Validation-Guided Repair Loop (at most 1 repair turn)
        if validated is None and enable_repair:
            repair_attempts = 1
            repair_prompt = build_repair_prompt(text, tier1_resp.text, errors)
            repair_resp = await self._invoke_model(
                model=initial_model,
                user_prompt=repair_prompt,
                est_tokens=estimate_tokens(SYSTEM_INSTRUCTION + repair_prompt),
            )
            _accumulate(repair_resp)
            validated, errors = _parse_and_validate(
                repair_resp.text, text, high_value_threshold_inr=threshold_inr
            )
            finish_reason = repair_resp.finish_reason
        else:
            finish_reason = tier1_resp.finish_reason

        grounding_passed = (
            validated is not None and verify_evidence_quote(text, validated.evidence_quote)
        )
        gate_passed = (
            validated is not None
            and grounding_passed
            and finish_reason.upper() == "STOP"
        )

        # Stage 3: FrugalGPT Confidence-Gated Escalation to Tier 2
        if not gate_passed:
            if not enable_cascade:
                raise InvalidModelOutputError(
                    f"Tier 1 model output failed validation/grounding gate: "
                    f"{errors or finish_reason}"
                )

            escalated = True
            final_model = self._settings.tier2_model
            logger.info(
                "Confidence gate failed; escalating to Tier 2 flagship model",
                extra={
                    "event": "frugalgpt_escalation",
                    "initial_model": initial_model,
                    "final_model": final_model,
                    "repair_attempts": repair_attempts,
                    "finish_reason": finish_reason,
                },
            )

            tier2_resp = await self._invoke_model(
                model=final_model,
                user_prompt=user_prompt,
                est_tokens=est_tokens,
            )
            _accumulate(tier2_resp)
            validated, tier2_errors = _parse_and_validate(
                tier2_resp.text, text, high_value_threshold_inr=threshold_inr
            )
            grounding_passed = (
                validated is not None
                and verify_evidence_quote(text, validated.evidence_quote)
            )
            if (
                validated is None
                or not grounding_passed
                or tier2_resp.finish_reason.upper() != "STOP"
            ):
                raise InvalidModelOutputError(
                    f"Tier 2 escalation output failed validation/grounding: "
                    f"{tier2_errors or tier2_resp.finish_reason}"
                )

        assert validated is not None
        latency_ms = max(1, int(round((time.perf_counter() - start) * 1000)))
        return TriagePipelineResult(
            result=validated,
            initial_model=initial_model,
            final_model=final_model,
            escalated=escalated,
            repair_attempts=repair_attempts,
            grounding_passed=grounding_passed,
            input_tokens=total_input_tokens,
            cached_tokens=total_cached_tokens,
            output_tokens=total_output_tokens,
            cost_inr=round(total_cost_inr, 6),
            latency_ms=latency_ms,
            prompt_version=self._settings.prompt_version,
        )
