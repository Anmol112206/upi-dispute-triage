"""FastAPI application factory, lifespan resource management, and middleware wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from upi_triage.api import ops, stream, triage
from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.coalescer import SingleflightCoalescer
from upi_triage.core.config import Settings, get_settings
from upi_triage.core.errors import TriageServiceError, triage_service_error_handler
from upi_triage.core.logging import RequestContextMiddleware, configure_logging
from upi_triage.db.repository import TriageRepository
from upi_triage.db.session import (
    create_db_engine,
    create_session_factory,
    ensure_schema_ready,
)
from upi_triage.llm.client import GeminiClient
from upi_triage.llm.pipeline import TriagePipeline


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    is_prod = resolved_settings.app_env == "production"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_db_engine(
            resolved_settings.get_database_url(),
            pool_size=resolved_settings.db_pool_size,
            max_overflow=resolved_settings.db_max_overflow,
        )
        session_factory = create_session_factory(engine)
        await ensure_schema_ready(engine, timeout_s=resolved_settings.db_schema_timeout_s)

        llm_client = GeminiClient(resolved_settings)
        coalescer = SingleflightCoalescer()
        admission_gate = AdaptiveAdmissionController.from_settings(resolved_settings)
        repository = TriageRepository()
        pipeline = TriagePipeline(
            client=llm_client,
            settings=resolved_settings,
            admission_gate=admission_gate,
        )

        app.state.settings = resolved_settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.llm_client = llm_client
        app.state.coalescer = coalescer
        app.state.admission_gate = admission_gate
        app.state.repository = repository
        app.state.pipeline = pipeline

        try:
            yield
        finally:
            await llm_client.aclose()
            await engine.dispose()

    app = FastAPI(
        title="UPI Dispute Triage Engine",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    app.add_middleware(RequestContextMiddleware)
    cors_origins = resolved_settings.get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Idempotency-Key", "X-Request-ID"],
            expose_headers=[
                "X-Initial-Model",
                "X-Final-Model",
                "X-Escalated",
                "X-Repair-Attempts",
                "X-Grounding-Passed",
                "X-Coalesced-Waiters",
                "X-Idempotency-Hit",
                "X-Input-Tokens",
                "X-Cached-Tokens",
                "X-Output-Tokens",
                "X-Cost-Inr",
                "X-Latency-Ms",
                "X-Request-ID",
                "Retry-After",
            ],
        )
    app.add_exception_handler(TriageServiceError, triage_service_error_handler)

    app.include_router(ops.router)
    app.include_router(triage.router)
    app.include_router(stream.router)

    return app


def __getattr__(name: str) -> FastAPI:
    """Lazily instantiate ASGI `app` when referenced by uvicorn without breaking test imports."""
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
