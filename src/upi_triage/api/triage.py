"""Structured dispute extraction endpoint: POST /v1/triage/extract."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from upi_triage.api.deps import (
    get_app_settings,
    get_coalescer,
    get_pipeline,
    get_repository,
    get_session_factory,
)
from upi_triage.core.coalescer import (
    SingleflightCoalescer,
    make_coalesce_key,
    make_content_hash,
)
from upi_triage.core.config import Settings
from upi_triage.db.repository import TriageRepository
from upi_triage.llm.pipeline import TriagePipeline
from upi_triage.schemas.triage import DisputeExtractRequest, DisputeTriageResult

router = APIRouter(prefix="/v1/triage", tags=["triage"])


@router.post("/extract", response_model=DisputeTriageResult)
async def extract_dispute(
    body: DisputeExtractRequest,
    response: Response,
    idempotency_key_header: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=128
    ),
    enable_repair: bool = Query(default=True, include_in_schema=False),
    enable_cascade: bool = Query(default=True, include_in_schema=False),
    settings: Settings = Depends(get_app_settings),
    coalescer: SingleflightCoalescer = Depends(get_coalescer),
    pipeline: TriagePipeline = Depends(get_pipeline),
    session_factory: async_sessionmaker[AsyncSession] = Depends(get_session_factory),
    repository: TriageRepository = Depends(get_repository),
) -> DisputeTriageResult:
    """Extract, validate, repair/cascade, and idempotently persist a UPI dispute ticket."""
    content_hash = make_content_hash(body.text)
    coalesce_key = make_coalesce_key(settings.prompt_version, body.text)
    cleaned_header = idempotency_key_header.strip() if idempotency_key_header else None
    effective_idempotency_key = cleaned_header or coalesce_key

    # L2 PostgreSQL Idempotency Lookup (short-lived session, closed before any LLM call)
    if enable_repair and enable_cascade:
        async with session_factory() as session:
            existing = await repository.get_by_idempotency_key(
                session, effective_idempotency_key
            )
        if existing is not None:
            response.headers["X-Initial-Model"] = existing.initial_model
            response.headers["X-Final-Model"] = existing.final_model
            response.headers["X-Escalated"] = str(existing.escalated).lower()
            response.headers["X-Repair-Attempts"] = str(existing.repair_attempts)
            response.headers["X-Grounding-Passed"] = str(existing.grounding_passed).lower()
            response.headers["X-Coalesced-Waiters"] = str(existing.coalesced_waiters)
            response.headers["X-Idempotency-Hit"] = "true"
            response.headers["X-Input-Tokens"] = str(existing.input_tokens)
            response.headers["X-Cached-Tokens"] = str(existing.cached_tokens)
            response.headers["X-Output-Tokens"] = str(existing.output_tokens)
            response.headers["X-Cost-Inr"] = f"{float(existing.cost_inr):.6f}"
            response.headers["X-Latency-Ms"] = str(existing.latency_ms)
            return DisputeTriageResult.model_validate(existing.extracted_data)

    # L1 In-Flight Singleflight Coalescer (keyed by content + prompt version + ablation flags)
    ablation_key = (
        coalesce_key
        if (enable_repair and enable_cascade)
        else f"{coalesce_key}:r={int(enable_repair)}:c={int(enable_cascade)}"
    )
    outcome = await coalescer.run(
        ablation_key,
        lambda: pipeline.extract(
            text=body.text,
            customer_tier=body.customer_tier,
            enable_repair=enable_repair,
            enable_cascade=enable_cascade,
        ),
    )
    pipeline_res = outcome.value

    # Acquire DB session ONLY after LLM inference completes (never across LLM network wait)
    if outcome.is_leader and enable_repair and enable_cascade:
        async with session_factory() as session:
            await repository.save_extraction_idempotent(
                session,
                idempotency_key=effective_idempotency_key,
                content_hash=content_hash,
                pipeline_result=pipeline_res,
                coalesced_waiters=outcome.coalesced_waiters,
            )

    response.headers["X-Initial-Model"] = pipeline_res.initial_model
    response.headers["X-Final-Model"] = pipeline_res.final_model
    response.headers["X-Escalated"] = str(pipeline_res.escalated).lower()
    response.headers["X-Repair-Attempts"] = str(pipeline_res.repair_attempts)
    response.headers["X-Grounding-Passed"] = str(pipeline_res.grounding_passed).lower()
    response.headers["X-Coalesced-Waiters"] = str(outcome.coalesced_waiters)
    response.headers["X-Idempotency-Hit"] = "false"
    response.headers["X-Input-Tokens"] = str(pipeline_res.input_tokens)
    response.headers["X-Cached-Tokens"] = str(pipeline_res.cached_tokens)
    response.headers["X-Output-Tokens"] = str(pipeline_res.output_tokens)
    response.headers["X-Cost-Inr"] = f"{pipeline_res.cost_inr:.6f}"
    response.headers["X-Latency-Ms"] = str(pipeline_res.latency_ms)

    return pipeline_res.result
