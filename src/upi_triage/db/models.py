"""SQLAlchemy 2.0 async ORM models matching PRD Section 4.6."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, Numeric, SmallInteger, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


class TriageExtractionORM(Base):
    """Idempotent persistence and telemetry audit record for UPI dispute extractions."""

    __tablename__ = "triage_extractions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    initial_model: Mapped[str] = mapped_column(String(64), nullable=False)
    final_model: Mapped[str] = mapped_column(String(64), nullable=False)
    escalated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    repair_attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    grounding_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    coalesced_waiters: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_inr: Mapped[Decimal] = mapped_column(
        Numeric(10, 6), nullable=False, default=Decimal("0.000000")
    )
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    extracted_data: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
