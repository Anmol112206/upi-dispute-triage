"""Unit tests for SingleflightCoalescer concurrency, shielding, and failure cleanup."""

from __future__ import annotations

import asyncio

import pytest

from upi_triage.core.coalescer import SingleflightCoalescer, make_coalesce_key


async def test_singleflight_coalesces_20_concurrent_identical_requests() -> None:
    coalescer = SingleflightCoalescer()
    key = make_coalesce_key("v1.0", "Paid   Rs 500   to merchant@ybl")
    upstream_calls = 0

    async def upstream_work() -> str:
        nonlocal upstream_calls
        upstream_calls += 1
        await asyncio.sleep(0.05)
        return "triage-result"

    outcomes = await asyncio.gather(*[coalescer.run(key, upstream_work) for _ in range(20)])

    assert upstream_calls == 1
    leaders = [o for o in outcomes if o.is_leader]
    followers = [o for o in outcomes if not o.is_leader]
    assert len(leaders) == 1
    assert len(followers) == 19
    assert leaders[0].coalesced_waiters == 19
    assert all(o.value == "triage-result" for o in outcomes)
    assert key not in coalescer.inflight


async def test_singleflight_shields_leader_when_follower_cancelled() -> None:
    coalescer = SingleflightCoalescer()
    key = "shield-key"
    started = asyncio.Event()
    release = asyncio.Event()

    async def upstream_work() -> str:
        started.set()
        await release.wait()
        return "done"

    leader_task = asyncio.create_task(coalescer.run(key, upstream_work))
    await started.wait()

    follower_task = asyncio.create_task(coalescer.run(key, upstream_work))
    await asyncio.sleep(0.01)
    follower_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await follower_task

    release.set()
    leader_outcome = await leader_task
    assert leader_outcome.value == "done"


async def test_singleflight_propagates_error_and_cleans_up_for_retry() -> None:
    coalescer = SingleflightCoalescer()
    key = "err-key"
    attempt = 0

    async def flaky() -> str:
        nonlocal attempt
        attempt += 1
        await asyncio.sleep(0.02)
        if attempt == 1:
            raise RuntimeError("transient failure")
        return "recovered"

    results = await asyncio.gather(
        coalescer.run(key, flaky),
        coalescer.run(key, flaky),
        return_exceptions=True,
    )
    assert all(isinstance(r, RuntimeError) for r in results)
    assert key not in coalescer.inflight

    retry_outcome = await coalescer.run(key, flaky)
    assert retry_outcome.value == "recovered"
    assert retry_outcome.is_leader is True
