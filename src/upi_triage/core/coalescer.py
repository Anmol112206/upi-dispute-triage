"""In-flight request coalescing ('Singleflight' pattern) keyed by SHA-256 content hash."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


def normalize_for_hash(text: str) -> str:
    """Normalize whitespace before SHA-256 fingerprinting."""
    return " ".join(text.strip().split())


def make_content_hash(text: str) -> str:
    """Return 64-char hex SHA-256 digest of normalized dispute text."""
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def make_coalesce_key(prompt_version: str, text: str) -> str:
    """Return SHA-256 key of '{prompt_version}:{normalized_text}'."""
    normalized = normalize_for_hash(text)
    payload = f"{prompt_version}:{normalized}".encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(slots=True)
class CoalesceOutcome[T]:
    """Result of executing or joining an in-flight Singleflight call."""

    value: T
    is_leader: bool
    coalesced_waiters: int


class SingleflightCoalescer:
    """Deduplicates concurrent identical requests into a single upstream execution."""

    def __init__(self) -> None:
        self.inflight: dict[str, asyncio.Future[object]] = {}
        self._waiters: dict[str, int] = {}

    async def run[T](
        self,
        key: str,
        factory: Callable[[], Awaitable[T]],
    ) -> CoalesceOutcome[T]:
        """Join an existing in-flight future or become leader and execute factory()."""
        existing = self.inflight.get(key)
        if existing is not None:
            self._waiters[key] = self._waiters.get(key, 0) + 1
            value = await asyncio.shield(existing)
            return CoalesceOutcome(value=value, is_leader=False, coalesced_waiters=0)  # type: ignore[arg-type]

        loop = asyncio.get_running_loop()
        future: asyncio.Future[object] = loop.create_future()
        self.inflight[key] = future
        self._waiters[key] = 0

        try:
            result = await factory()
            waiter_count = self._waiters.get(key, 0)
            if not future.done():
                future.set_result(result)
            return CoalesceOutcome(
                value=result,
                is_leader=True,
                coalesced_waiters=waiter_count,
            )
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                # Mark exception retrieved so 0-waiter failures do not emit asyncio warnings
                future.exception()
            raise
        finally:
            self.inflight.pop(key, None)
            self._waiters.pop(key, None)
