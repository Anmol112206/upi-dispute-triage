"""Pydantic v2 request, response, and domain contracts for UPI Dispute Triage."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from upi_triage.core.verifier import verify_evidence_quote

DisputeCategory = Literal[
    "UPI_DEBIT_NOT_CREDITED",
    "REFUND_DELAY",
    "DUPLICATE_CHARGE",
    "MERCHANT_SETTLEMENT",
    "FRAUD_UNAUTHORIZED",
    "OTHER",
]
DisputePriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
DisputeSentiment = Literal["CALM", "FRUSTRATED", "URGENT"]
CustomerTier = Literal["standard", "merchant", "vip"]
ResponseTone = Literal["empathetic", "formal"]


def _strip_text(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip()
    return value


class DisputeExtractRequest(BaseModel):
    """Strict input contract for POST /v1/triage/extract."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=10, max_length=15_000)
    customer_tier: CustomerTier = "standard"

    @field_validator("text", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> Any:
        return _strip_text(value)


class DisputeTriageResult(BaseModel):
    """Strict output contract for structured UPI dispute triage."""

    model_config = ConfigDict(extra="forbid")

    category: DisputeCategory
    priority: DisputePriority
    sentiment: DisputeSentiment
    amount_inr: float | None = Field(default=None, gt=0, le=10_000_000)
    utr_number: str | None = Field(default=None, pattern=r"^\d{12}$")
    order_id: str | None = None
    merchant_vpa: str | None = None
    requires_human_escalation: bool
    evidence_quote: str | None = None
    summary: str = Field(..., min_length=1, max_length=240)

    @field_validator("utr_number", "order_id", "merchant_vpa", "evidence_quote", mode="before")
    @classmethod
    def empty_string_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value

    @model_validator(mode="after")
    def validate_business_and_grounding_rules(
        self, info: ValidationInfo
    ) -> DisputeTriageResult:
        """Enforce high-value/fraud escalation and optional source-text grounding check."""
        context = info.context or {}
        threshold_inr = float(context.get("high_value_threshold_inr", 5000.0))

        high_value_debit = (
            self.category == "UPI_DEBIT_NOT_CREDITED"
            and self.amount_inr is not None
            and self.amount_inr >= threshold_inr
        )
        if (self.category == "FRAUD_UNAUTHORIZED" or high_value_debit) and (
            not self.requires_human_escalation
        ):
            raise ValueError(
                f"requires_human_escalation must be True for FRAUD_UNAUTHORIZED or "
                f"UPI_DEBIT_NOT_CREDITED with amount_inr >= {threshold_inr:g}."
            )

        source_text = context.get("source_text")
        if source_text is not None and not verify_evidence_quote(
            source_text, self.evidence_quote
        ):
            raise ValueError(
                "evidence_quote must appear verbatim inside the input dispute text or be null."
            )

        return self


class DisputeStreamRequest(BaseModel):
    """Strict input contract for POST /v1/triage/stream."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=10, max_length=15_000)
    customer_name: str | None = Field(default=None, max_length=120)
    tone: ResponseTone = "empathetic"

    @field_validator("text", "customer_name", mode="before")
    @classmethod
    def strip_optional_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped
        return value

    @field_validator("customer_name")
    @classmethod
    def empty_customer_name_to_none(cls, value: str | None) -> str | None:
        if value is not None and not value:
            return None
        return value


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: Literal["ok"] = "ok"
    env: str


class ReadyResponse(BaseModel):
    """Response model for GET /ready."""

    status: Literal["ready"] = "ready"
    database: Literal["ok"] = "ok"


class MetricsSummaryResponse(BaseModel):
    """Operational telemetry aggregated directly in PostgreSQL."""

    total_extractions: int
    coalesced_requests: int
    escalation_rate_pct: float
    repair_recovery_rate_pct: float
    prefix_cache_hit_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_inr: float
    total_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0


class ErrorResponse(BaseModel):
    """Unified error envelope for TriageServiceError responses."""

    error_code: str
    message: str
    request_id: str
    retry_after_s: int | None = None
