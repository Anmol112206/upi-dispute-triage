"""Domain exception hierarchy and unified HTTP error mapping."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from upi_triage.core.logging import get_request_id


class TriageServiceError(Exception):
    """Base exception for all structured error responses in UPI Triage."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"
    default_message: str = "An unexpected internal error occurred."
    retry_after_s: int | None = None

    def __init__(
        self,
        message: str | None = None,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        retry_after_s: int | None = None,
    ) -> None:
        self.message = message or self.default_message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        if retry_after_s is not None:
            self.retry_after_s = retry_after_s
        super().__init__(self.message)


class BackpressureLimitError(TriageServiceError):
    """Raised when admission capacity cannot be acquired within wait timeout (HTTP 429)."""

    status_code = 429
    error_code = "MODEL_RATE_LIMITED"
    default_message = (
        "Upstream inference capacity is temporarily saturated. Retry after backoff."
    )
    retry_after_s = 2


class PermanentProviderError(TriageServiceError):
    """Raised on non-retryable upstream auth/request errors (HTTP 502)."""

    status_code = 502
    error_code = "UPSTREAM_PROVIDER_ERROR"
    default_message = "Upstream model provider rejected the request."
    retry_after_s = None


class InvalidModelOutputError(TriageServiceError):
    """Raised when model output remains invalid/ungrounded after repair & escalation (HTTP 502)."""

    status_code = 502
    error_code = "INVALID_MODEL_OUTPUT"
    default_message = "Model output failed schema or grounding verification."
    retry_after_s = None


class TransientProviderError(TriageServiceError):
    """Raised when transient upstream overload persists after bounded retries (HTTP 503)."""

    status_code = 503
    error_code = "UPSTREAM_SERVICE_UNAVAILABLE"
    default_message = "Upstream model provider is temporarily unavailable."
    retry_after_s = 2


class UpstreamTimeoutError(TriageServiceError):
    """Raised when upstream model call times out after bounded retries (HTTP 504)."""

    status_code = 504
    error_code = "UPSTREAM_TIMEOUT"
    default_message = "Upstream model request timed out."
    retry_after_s = 2


async def triage_service_error_handler(
    request: Request, exc: TriageServiceError
) -> JSONResponse:
    """FastAPI exception handler mapping TriageServiceError to uniform JSON."""
    payload: dict[str, object] = {
        "error_code": exc.error_code,
        "message": exc.message,
        "request_id": get_request_id(),
    }
    if exc.retry_after_s is not None:
        payload["retry_after_s"] = exc.retry_after_s

    headers: dict[str, str] = {}
    if exc.retry_after_s is not None:
        headers["Retry-After"] = str(exc.retry_after_s)

    return JSONResponse(status_code=exc.status_code, content=payload, headers=headers)
