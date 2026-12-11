"""Bounded exponential backoff with full jitter and cancellation-safe retry loop."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable

from upi_triage.core.errors import TransientProviderError, UpstreamTimeoutError

logger = logging.getLogger("upi_triage.retry")

TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_HTTP_STATUS_CODES = frozenset({400, 401, 403, 404})


def compute_backoff_delay(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 4.0,
) -> float:
    """Compute full-jitter exponential backoff delay for retry attempt (0-indexed)."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    cap = min(max_delay, base_delay * (2**attempt))
    return random.uniform(0.0, cap)


async def run_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 2,
    base_delay: float = 0.5,
    max_delay: float = 4.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute an async operation with bounded retries on transient/timeout errors.

    Never retries PermanentProviderError or other non-transient exceptions.
    Always logs and immediately re-raises asyncio.CancelledError.
    """
    attempt = 0
    while True:
        try:
            return await operation()
        except asyncio.CancelledError:
            logger.warning(
                "Async operation cancelled; aborting without retry",
                extra={"event": "llm_cancelled", "attempt": attempt},
            )
            raise
        except (TransientProviderError, UpstreamTimeoutError) as exc:
            if attempt >= max_retries:
                logger.error(
                    "Transient upstream error exhausted retry budget",
                    extra={
                        "event": "llm_retry_exhausted",
                        "attempt": attempt,
                        "error_code": exc.error_code,
                    },
                )
                raise

            delay = compute_backoff_delay(
                attempt=attempt,
                base_delay=base_delay,
                max_delay=max_delay,
            )
            logger.warning(
                "Transient upstream error; scheduling jittered retry",
                extra={
                    "event": "llm_retry_scheduled",
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "delay_s": round(delay, 3),
                    "error_code": exc.error_code,
                },
            )
            attempt += 1
            await sleep_fn(delay)
