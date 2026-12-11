"""Operations & observability endpoints: /health, /ready, /v1/metrics/summary."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from upi_triage.api.deps import get_app_settings, get_db_session, get_repository
from upi_triage.core.config import Settings
from upi_triage.db.repository import TriageRepository
from upi_triage.schemas.triage import HealthResponse, MetricsSummaryResponse, ReadyResponse

router = APIRouter(tags=["operations"])


@router.get("/health", response_model=HealthResponse)
async def health_probe(
    settings: Settings = Depends(get_app_settings),
) -> HealthResponse:
    """Zero-dependency liveness probe (<10 ms)."""
    return HealthResponse(status="ok", env=settings.app_env)


@router.get("/ready", response_model=ReadyResponse)
async def readiness_probe(
    settings: Settings = Depends(get_app_settings),
    session: AsyncSession = Depends(get_db_session),
    repository: TriageRepository = Depends(get_repository),
) -> ReadyResponse | JSONResponse:
    """Readiness probe executing SELECT 1 against PostgreSQL with 2s timeout."""
    is_ready = await repository.check_ready(
        session, timeout_s=settings.db_readiness_timeout_s
    )
    if not is_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "database": "down"},
        )
    return ReadyResponse(status="ready", database="ok")


@router.get("/v1/metrics/summary", response_model=MetricsSummaryResponse)
async def metrics_summary(
    session: AsyncSession = Depends(get_db_session),
    repository: TriageRepository = Depends(get_repository),
) -> MetricsSummaryResponse:
    """Return live operational metrics aggregated inside PostgreSQL."""
    return await repository.get_metrics_summary(session)
