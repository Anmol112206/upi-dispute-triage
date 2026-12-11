"""Unit tests for TPM bucket + AIMD adaptive concurrency admission controller."""

from __future__ import annotations

import asyncio

import pytest

from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.errors import BackpressureLimitError


async def test_aimd_additive_increase_and_multiplicative_decrease() -> None:
    gate = AdaptiveAdmissionController(
        tpm_budget=100_000,
        initial_concurrency=6,
        min_concurrency=1,
        max_concurrency=16,
        wait_timeout_s=0.5,
        success_threshold=10,
    )
    assert gate.concurrency_limit == 6

    for _ in range(10):
        async with gate.acquire(100) as lease:
            lease.record_success()
    assert gate.concurrency_limit == 7

    async with gate.acquire(100) as lease:
        lease.record_throttle()
    assert gate.concurrency_limit == 3

    async with gate.acquire(100) as lease:
        lease.record_throttle()
    assert gate.concurrency_limit == 1

    # Floor stays at min_concurrency=1
    async with gate.acquire(100) as lease:
        lease.record_throttle()
    assert gate.concurrency_limit == 1

    # Floor respects min_concurrency=2
    gate2 = AdaptiveAdmissionController(
        tpm_budget=100_000,
        initial_concurrency=6,
        min_concurrency=2,
        max_concurrency=16,
    )
    gate2.record_throttle()
    assert gate2.concurrency_limit == 3
    gate2.record_throttle()
    assert gate2.concurrency_limit == 2
    gate2.record_throttle()
    assert gate2.concurrency_limit == 2


async def test_admission_sheds_load_with_429_after_wait_timeout() -> None:
    gate = AdaptiveAdmissionController(
        tpm_budget=100_000,
        initial_concurrency=1,
        max_concurrency=4,
        wait_timeout_s=0.05,
    )
    entered = asyncio.Event()
    hold = asyncio.Event()

    async def holder() -> None:
        async with gate.acquire(50) as lease:
            entered.set()
            await hold.wait()
            lease.record_success()

    task = asyncio.create_task(holder())
    await entered.wait()

    with pytest.raises(BackpressureLimitError) as exc_info:
        async with gate.acquire(50):
            pass

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_s == 2

    hold.set()
    await task


async def test_tpm_bucket_sheds_when_budget_exhausted_and_refill_too_slow() -> None:
    fake_now = 100.0

    def clock() -> float:
        return fake_now

    gate = AdaptiveAdmissionController(
        tpm_budget=600,  # 10 tokens/sec
        initial_concurrency=4,
        max_concurrency=4,
        wait_timeout_s=0.2,
        clock=clock,
    )

    async with gate.acquire(550) as lease:
        lease.record_success()

    # Remaining = 50 tokens; asking for 100 needs 5s > 0.2s wait timeout
    with pytest.raises(BackpressureLimitError):
        async with gate.acquire(100):
            pass

    # Advance clock 10 seconds -> +100 tokens refilled
    fake_now += 10.0
    async with gate.acquire(100) as lease:
        lease.record_success()
