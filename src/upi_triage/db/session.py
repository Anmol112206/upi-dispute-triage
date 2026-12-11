"""Async SQLAlchemy engine and session factory management."""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from upi_triage.db.models import Base

logger = logging.getLogger("upi_triage.db")


def create_db_engine(
    database_url: str,
    *,
    pool_size: int = 5,
    max_overflow: int = 5,
) -> AsyncEngine:
    """Create an AsyncEngine with configurable pooling for PostgreSQL."""
    if database_url.startswith("sqlite"):
        return create_async_engine(database_url, echo=False)
    return create_async_engine(
        database_url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
        echo=False,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async_sessionmaker bound to the given engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def ensure_schema_ready(engine: AsyncEngine, timeout_s: float = 3.0) -> bool:
    """Best-effort schema creation on startup without stalling app readiness."""
    try:
        async def _create() -> None:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

        await asyncio.wait_for(_create(), timeout=timeout_s)
        return True
    except Exception as exc:
        logger.warning(
            "Database schema bootstrap skipped/deferred; /ready will reflect DB status",
            extra={"event": "db_bootstrap_deferred", "error": str(exc)},
        )
        return False
