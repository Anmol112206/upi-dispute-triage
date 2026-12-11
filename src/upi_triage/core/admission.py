"""Token-aware TPM bucket + AIMD adaptive concurrency admission controller."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from upi_triage.core.config import Settings
from upi_triage.core.errors import BackpressureLimitError


class AdmissionLease:
    """Handle yielded to callers inside admission_gate.acquire() to report outcomes."""

    def __init__(self, controller: AdaptiveAdmissionController) -> None:
        self._controller = controller
        self._recorded = False

    def record_success(self) -> None:
        if not self._recorded:
            self._recorded = True
            self._controller.record_success()

    def record_throttle(self) -> None:
        if not self._recorded:
            self._recorded = True
            self._controller.record_throttle()


class AdaptiveAdmissionController:
    """Combines a token-per-minute bucket with an AIMD concurrency window."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tpm_budget: int | None = None,
        initial_concurrency: int | None = None,
        min_concurrency: int | None = None,
        max_concurrency: int | None = None,
        wait_timeout_s: float | None = None,
        success_threshold: int | None = None,
        retry_after_s: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        fields = Settings.model_fields
        resolved_tpm = (
            tpm_budget
            if tpm_budget is not None
            else (
                settings.tpm_budget
                if settings is not None
                else int(fields["tpm_budget"].default)
            )
        )
        resolved_initial = (
            initial_concurrency
            if initial_concurrency is not None
            else (
                settings.initial_concurrency
                if settings is not None
                else int(fields["initial_concurrency"].default)
            )
        )
        resolved_min = (
            min_concurrency
            if min_concurrency is not None
            else (
                settings.min_concurrency
                if settings is not None
                else min(resolved_initial, int(fields["min_concurrency"].default))
            )
        )
        resolved_max = (
            max_concurrency
            if max_concurrency is not None
            else (
                settings.max_concurrency
                if settings is not None
                else int(fields["max_concurrency"].default)
            )
        )
        resolved_wait = (
            wait_timeout_s
            if wait_timeout_s is not None
            else (
                settings.admission_wait_timeout_s
                if settings is not None
                else float(fields["admission_wait_timeout_s"].default)
            )
        )
        resolved_threshold = (
            success_threshold
            if success_threshold is not None
            else (
                settings.aimd_success_threshold
                if settings is not None
                else int(fields["aimd_success_threshold"].default)
            )
        )
        resolved_retry_after = (
            retry_after_s
            if retry_after_s is not None
            else (
                settings.error_retry_after_s
                if settings is not None
                else int(fields["error_retry_after_s"].default)
            )
        )

        if resolved_tpm < 1:
            raise ValueError("tpm_budget must be >= 1")
        if resolved_min < 1:
            raise ValueError("min_concurrency must be >= 1")
        if resolved_initial < resolved_min:
            raise ValueError("initial_concurrency must be >= min_concurrency")
        if resolved_max < resolved_initial:
            raise ValueError("max_concurrency must be >= initial_concurrency")

        self.tpm_budget = float(resolved_tpm)
        self._refill_rate_per_s = self.tpm_budget / 60.0
        self.available_tokens = float(resolved_tpm)

        self.concurrency_limit = resolved_initial
        self.min_concurrency = resolved_min
        self.max_concurrency = resolved_max
        self.wait_timeout_s = resolved_wait
        self.success_threshold = resolved_threshold
        self.retry_after_s = resolved_retry_after

        self.active_count = 0
        self.consecutive_successes = 0

        self._clock = clock
        self._last_refill = clock()
        self._cond = asyncio.Condition()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> AdaptiveAdmissionController:
        """Construct an AdaptiveAdmissionController directly from Settings."""
        return cls(settings=settings, clock=clock)

    def _refill_tokens(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            self.available_tokens = min(
                self.tpm_budget,
                self.available_tokens + elapsed * self._refill_rate_per_s,
            )
            self._last_refill = now

    def record_success(self) -> None:
        """AIMD additive increase: +1 concurrency after N consecutive successes."""
        self.consecutive_successes += 1
        if self.consecutive_successes >= self.success_threshold:
            self.consecutive_successes = 0
            if self.concurrency_limit < self.max_concurrency:
                self.concurrency_limit += 1

    def record_throttle(self) -> None:
        """AIMD multiplicative decrease: halve concurrency down to min_concurrency."""
        self.consecutive_successes = 0
        self.concurrency_limit = max(self.min_concurrency, self.concurrency_limit // 2)

    @asynccontextmanager
    async def acquire(self, est_tokens: int) -> AsyncIterator[AdmissionLease]:
        """Acquire concurrency slot and TPM tokens or shed load with HTTP 429."""
        needed_tokens = float(max(0, min(est_tokens, int(self.tpm_budget))))
        deadline = self._clock() + self.wait_timeout_s

        async with self._cond:
            while True:
                self._refill_tokens()
                has_slot = self.active_count < self.concurrency_limit
                has_tokens = self.available_tokens >= needed_tokens

                if has_slot and has_tokens:
                    self.active_count += 1
                    self.available_tokens -= needed_tokens
                    break

                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise BackpressureLimitError(retry_after_s=self.retry_after_s)

                wait_for_s = remaining
                if has_slot and not has_tokens and self._refill_rate_per_s > 0:
                    token_wait = (needed_tokens - self.available_tokens) / self._refill_rate_per_s
                    if token_wait > remaining:
                        raise BackpressureLimitError(retry_after_s=self.retry_after_s)
                    wait_for_s = min(remaining, max(0.005, token_wait))

                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=wait_for_s)
                except TimeoutError:
                    # If waiting for token refill, loop once to check updated clock/tokens
                    if self._clock() >= deadline:
                        raise BackpressureLimitError(
                            retry_after_s=self.retry_after_s
                        ) from None

        lease = AdmissionLease(self)
        try:
            yield lease
        finally:
            async with self._cond:
                self.active_count = max(0, self.active_count - 1)
                self._cond.notify_all()
