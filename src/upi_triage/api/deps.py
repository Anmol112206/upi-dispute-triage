"""FastAPI Depends() providers reading initialized dependencies from app.state."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.coalescer import SingleflightCoalescer
from upi_triage.core.config import Settings
from upi_triage.db.repository import TriageRepository
from upi_triage.llm.pipeline import TriagePipeline


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_coalescer(request: Request) -> SingleflightCoalescer:
    return request.app.state.coalescer


def get_admission_gate(request: Request) -> AdaptiveAdmissionController:
    return request.app.state.admission_gate


def get_pipeline(request: Request) -> TriagePipeline:
    return request.app.state.pipeline


def get_llm_client(request: Request):
    return request.app.state.llm_client


def get_repository(request: Request) -> TriageRepository:
    return request.app.state.repository


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    return request.app.state.session_factory


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession for non-LLM DB endpoints (/ready, /v1/metrics/summary)."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        yield session
