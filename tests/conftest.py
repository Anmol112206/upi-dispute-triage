"""Shared pytest fixtures and offline fakes for unit and integration tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from upi_triage.core.config import Settings
from upi_triage.db.models import Base
from upi_triage.db.session import create_db_engine, create_session_factory
from upi_triage.llm.client import StreamChunk
from upi_triage.llm.pipeline import LLMResponse


@pytest.fixture
def test_settings() -> Settings:
    """Offline test Settings using in-memory SQLite."""
    return Settings(
        _env_file=None,
        app_env="development",
        log_level="INFO",
        gemini_api_key="test-gemini-key",
        database_url="sqlite+aiosqlite:///:memory:",
        tier1_model="gemini-2.5-flash-lite",
        tier2_model="gemini-2.5-pro",
        stream_model="gemini-2.5-flash-lite",
        tpm_budget=250_000,
        initial_concurrency=6,
        max_concurrency=16,
        admission_wait_timeout_s=0.3,
        aimd_success_threshold=10,
        llm_max_retries=2,
        llm_retry_base_delay_s=0.01,
        llm_retry_max_delay_s=0.02,
        stream_heartbeat_interval_s=0.05,
        db_readiness_timeout_s=1.0,
    )


@dataclass
class FakeLLMClient:
    """Configurable async fake LLM client for deterministic offline tests."""

    json_responses: list[LLMResponse | Exception] = field(default_factory=list)
    stream_chunks: list[StreamChunk | Exception] = field(default_factory=list)
    delay_s: float = 0.0
    stream_chunk_delay_s: float = 0.0
    json_calls: list[dict[str, Any]] = field(default_factory=list)
    stream_calls: list[dict[str, Any]] = field(default_factory=list)
    stream_closed: bool = False

    async def generate_json(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: Any = None,
    ) -> LLMResponse:
        self.json_calls.append(
            {
                "model": model,
                "system_instruction": system_instruction,
                "user_prompt": user_prompt,
            }
        )
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)

        if not self.json_responses:
            raise AssertionError("FakeLLMClient ran out of configured json_responses")

        item = (
            self.json_responses.pop(0)
            if len(self.json_responses) > 1
            else self.json_responses[0]
        )
        if isinstance(item, Exception):
            raise item
        return item

    async def stream_text(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
    ) -> AsyncIterator[StreamChunk]:
        self.stream_calls.append(
            {
                "model": model,
                "system_instruction": system_instruction,
                "user_prompt": user_prompt,
            }
        )
        try:
            for item in self.stream_chunks:
                if self.stream_chunk_delay_s > 0:
                    await asyncio.sleep(self.stream_chunk_delay_s)
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.stream_closed = True

    async def aclose(self) -> None:
        return None


@pytest.fixture
async def sqlite_session_factory():
    """Provide an initialized async SQLite in-memory session factory."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        await engine.dispose()
