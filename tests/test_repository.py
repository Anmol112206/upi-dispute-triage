"""Unit tests for idempotent repository persistence and SQL metrics aggregation."""

from __future__ import annotations

from upi_triage.db.repository import TriageRepository
from upi_triage.llm.pipeline import TriagePipelineResult
from upi_triage.schemas.triage import DisputeTriageResult


def _make_pipeline_result(
    *,
    escalated: bool = False,
    repair_attempts: int = 0,
    latency_ms: int = 400,
    input_tokens: int = 1000,
    cached_tokens: int = 800,
    cost_inr: float = 0.015,
) -> TriagePipelineResult:
    return TriagePipelineResult(
        result=DisputeTriageResult(
            category="UPI_DEBIT_NOT_CREDITED",
            priority="MEDIUM",
            sentiment="FRUSTRATED",
            amount_inr=1200.0,
            utr_number="412345678901",
            order_id="ORD-1",
            merchant_vpa="shop@ybl",
            requires_human_escalation=False,
            evidence_quote="Paid Rs 1200 UTR 412345678901",
            summary="Debit not credited for ORD-1.",
        ),
        initial_model="gemini-2.5-flash-lite",
        final_model="gemini-2.5-pro" if escalated else "gemini-2.5-flash-lite",
        escalated=escalated,
        repair_attempts=repair_attempts,
        grounding_passed=True,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=100,
        cost_inr=cost_inr,
        latency_ms=latency_ms,
    )


async def test_repository_idempotency_and_metrics_summary(sqlite_session_factory) -> None:
    repo = TriageRepository()
    async with sqlite_session_factory() as session:
        assert await repo.check_ready(session) is True

        inserted_1 = await repo.save_extraction_idempotent(
            session,
            idempotency_key="idem-1",
            content_hash="a" * 64,
            pipeline_result=_make_pipeline_result(
                escalated=False, repair_attempts=0, latency_ms=300, cost_inr=0.01
            ),
            coalesced_waiters=3,
        )
        # Duplicate idempotency_key must NO-OP via ON CONFLICT DO NOTHING
        inserted_2 = await repo.save_extraction_idempotent(
            session,
            idempotency_key="idem-1",
            content_hash="a" * 64,
            pipeline_result=_make_pipeline_result(
                escalated=True, repair_attempts=1, latency_ms=900, cost_inr=0.10
            ),
            coalesced_waiters=0,
        )
        assert inserted_1 is True
        assert inserted_2 is False

        # Second distinct extraction (repaired and recovered)
        await repo.save_extraction_idempotent(
            session,
            idempotency_key="idem-2",
            content_hash="b" * 64,
            pipeline_result=_make_pipeline_result(
                escalated=False, repair_attempts=1, latency_ms=500, cost_inr=0.02
            ),
            coalesced_waiters=0,
        )
        # Third distinct extraction (repaired and escalated)
        await repo.save_extraction_idempotent(
            session,
            idempotency_key="idem-3",
            content_hash="c" * 64,
            pipeline_result=_make_pipeline_result(
                escalated=True, repair_attempts=1, latency_ms=1100, cost_inr=0.09
            ),
            coalesced_waiters=1,
        )

        existing = await repo.get_by_idempotency_key(session, "idem-1")
        assert existing is not None
        assert existing.coalesced_waiters == 3

        summary = await repo.get_metrics_summary(session)
        assert summary.total_extractions == 3
        assert summary.coalesced_requests == 4
        assert summary.escalation_rate_pct == 33.33
        assert summary.repair_recovery_rate_pct == 50.0
        assert summary.prefix_cache_hit_pct == 80.0
        assert summary.p50_latency_ms == 500.0
        assert summary.p95_latency_ms == 1040.0
        assert summary.total_cost_inr == 0.12
        assert summary.total_input_tokens == 3000
        assert summary.total_cached_tokens == 2400
        assert summary.total_output_tokens == 300
