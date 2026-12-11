"""Idempotent extraction persistence and PostgreSQL SQL analytics repository."""

from __future__ import annotations

import asyncio
import math
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import case, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from upi_triage.db.models import TriageExtractionORM
from upi_triage.llm.pipeline import TriagePipelineResult
from upi_triage.schemas.triage import MetricsSummaryResponse


class TriageRepository:
    """Data-access layer for triage extractions and operational SQL metrics."""

    async def check_ready(self, session: AsyncSession, timeout_s: float = 2.0) -> bool:
        """Verify PostgreSQL connectivity via SELECT 1 within timeout_s."""
        try:
            await asyncio.wait_for(session.execute(text("SELECT 1")), timeout=timeout_s)
            return True
        except Exception:
            return False

    async def get_by_idempotency_key(
        self, session: AsyncSession, idempotency_key: str
    ) -> TriageExtractionORM | None:
        """Fetch an existing extraction record by idempotency_key (L2 cache)."""
        stmt = select(TriageExtractionORM).where(
            TriageExtractionORM.idempotency_key == idempotency_key
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def save_extraction_idempotent(
        self,
        session: AsyncSession,
        *,
        idempotency_key: str,
        content_hash: str,
        pipeline_result: TriagePipelineResult,
        coalesced_waiters: int,
    ) -> bool:
        """Persist extraction using INSERT ... ON CONFLICT (idempotency_key) DO NOTHING."""
        values = {
            "id": uuid.uuid4(),
            "idempotency_key": idempotency_key,
            "content_hash": content_hash,
            "prompt_version": pipeline_result.prompt_version,
            "initial_model": pipeline_result.initial_model,
            "final_model": pipeline_result.final_model,
            "escalated": pipeline_result.escalated,
            "repair_attempts": pipeline_result.repair_attempts,
            "grounding_passed": pipeline_result.grounding_passed,
            "coalesced_waiters": coalesced_waiters,
            "input_tokens": pipeline_result.input_tokens,
            "cached_tokens": pipeline_result.cached_tokens,
            "output_tokens": pipeline_result.output_tokens,
            "cost_inr": Decimal(f"{pipeline_result.cost_inr:.6f}"),
            "latency_ms": pipeline_result.latency_ms,
            "extracted_data": pipeline_result.result.model_dump(mode="json"),
            "created_at": datetime.now(UTC),
        }

        dialect_name = session.bind.dialect.name if session.bind is not None else "postgresql"
        if dialect_name == "sqlite":
            stmt = (
                sqlite_insert(TriageExtractionORM)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["idempotency_key"])
            )
        else:
            stmt = (
                pg_insert(TriageExtractionORM)
                .values(**values)
                .on_conflict_do_nothing(index_elements=["idempotency_key"])
            )

        res = await session.execute(stmt)
        await session.commit()
        return bool(res.rowcount and res.rowcount > 0)

    async def get_metrics_summary(self, session: AsyncSession) -> MetricsSummaryResponse:
        """Compute latency percentiles, escalation/repair/cache rates, and INR cost."""
        dialect_name = session.bind.dialect.name if session.bind is not None else "postgresql"

        total_count = func.count(TriageExtractionORM.id)
        coalesced_sum = func.coalesce(func.sum(TriageExtractionORM.coalesced_waiters), 0)
        escalated_sum = func.coalesce(
            func.sum(case((TriageExtractionORM.escalated.is_(True), 1), else_=0)), 0
        )
        repaired_total = func.coalesce(
            func.sum(case((TriageExtractionORM.repair_attempts > 0, 1), else_=0)), 0
        )
        repaired_recovered = func.coalesce(
            func.sum(
                case(
                    (
                        (TriageExtractionORM.repair_attempts > 0)
                        & (TriageExtractionORM.escalated.is_(False)),
                        1,
                    ),
                    else_=0,
                )
            ),
            0,
        )
        input_sum = func.coalesce(func.sum(TriageExtractionORM.input_tokens), 0)
        cached_sum = func.coalesce(func.sum(TriageExtractionORM.cached_tokens), 0)
        output_sum = func.coalesce(func.sum(TriageExtractionORM.output_tokens), 0)
        cost_sum = func.coalesce(func.sum(TriageExtractionORM.cost_inr), 0)

        if dialect_name == "postgresql":
            p50_expr = func.coalesce(
                func.percentile_cont(0.50).within_group(TriageExtractionORM.latency_ms),
                0.0,
            )
            p95_expr = func.coalesce(
                func.percentile_cont(0.95).within_group(TriageExtractionORM.latency_ms),
                0.0,
            )
            stmt = select(
                total_count.label("total_extractions"),
                coalesced_sum.label("coalesced_requests"),
                escalated_sum.label("escalated_count"),
                repaired_total.label("repaired_total"),
                repaired_recovered.label("repaired_recovered"),
                input_sum.label("input_tokens"),
                cached_sum.label("cached_tokens"),
                output_sum.label("output_tokens"),
                cost_sum.label("total_cost_inr"),
                p50_expr.label("p50_latency_ms"),
                p95_expr.label("p95_latency_ms"),
            )
            row = (await session.execute(stmt)).one()
            p50_ms = float(row.p50_latency_ms or 0.0)
            p95_ms = float(row.p95_latency_ms or 0.0)
        else:
            stmt = select(
                total_count.label("total_extractions"),
                coalesced_sum.label("coalesced_requests"),
                escalated_sum.label("escalated_count"),
                repaired_total.label("repaired_total"),
                repaired_recovered.label("repaired_recovered"),
                input_sum.label("input_tokens"),
                cached_sum.label("cached_tokens"),
                output_sum.label("output_tokens"),
                cost_sum.label("total_cost_inr"),
            )
            row = (await session.execute(stmt)).one()
            lat_rows = (
                await session.execute(
                    select(TriageExtractionORM.latency_ms).order_by(
                        TriageExtractionORM.latency_ms
                    )
                )
            ).scalars().all()
            p50_ms = _percentile(lat_rows, 0.50)
            p95_ms = _percentile(lat_rows, 0.95)

        total = int(row.total_extractions or 0)
        coalesced = int(row.coalesced_requests or 0)
        escalated_cnt = int(row.escalated_count or 0)
        repaired_tot = int(row.repaired_total or 0)
        repaired_rec = int(row.repaired_recovered or 0)
        in_toks = int(row.input_tokens or 0)
        cached_toks = int(row.cached_tokens or 0)
        out_toks = int(row.output_tokens or 0)
        cost_inr = float(row.total_cost_inr or 0.0)

        escalation_rate = round((100.0 * escalated_cnt / total), 2) if total > 0 else 0.0
        repair_recovery_rate = (
            round((100.0 * repaired_rec / repaired_tot), 2) if repaired_tot > 0 else 0.0
        )
        cache_hit_pct = round((100.0 * cached_toks / in_toks), 2) if in_toks > 0 else 0.0

        return MetricsSummaryResponse(
            total_extractions=total,
            coalesced_requests=coalesced,
            escalation_rate_pct=escalation_rate,
            repair_recovery_rate_pct=repair_recovery_rate,
            prefix_cache_hit_pct=cache_hit_pct,
            p50_latency_ms=round(p50_ms, 2),
            p95_latency_ms=round(p95_ms, 2),
            total_cost_inr=round(cost_inr, 6),
            total_input_tokens=in_toks,
            total_cached_tokens=cached_toks,
            total_output_tokens=out_toks,
        )


def _percentile(sorted_values: list[int], q: float) -> float:
    """Linear-interpolation percentile matching PostgreSQL PERCENTILE_CONT."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)
