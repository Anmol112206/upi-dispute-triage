"""SSE customer response draft streaming endpoint: POST /v1/triage/stream."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from upi_triage.api.deps import get_admission_gate, get_app_settings, get_llm_client
from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.config import Settings
from upi_triage.core.errors import TriageServiceError
from upi_triage.core.logging import get_request_id
from upi_triage.llm.pipeline import estimate_tokens
from upi_triage.prompts.triage_v1 import STREAM_SYSTEM_INSTRUCTION, build_stream_user_prompt
from upi_triage.schemas.triage import DisputeStreamRequest

logger = logging.getLogger("upi_triage.stream")

router = APIRouter(prefix="/v1/triage", tags=["triage"])


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/stream")
async def stream_customer_draft(
    body: DisputeStreamRequest,
    request: Request,
    settings: Settings = Depends(get_app_settings),
    llm_client: Any = Depends(get_llm_client),
    admission_gate: AdaptiveAdmissionController = Depends(get_admission_gate),
) -> StreamingResponse:
    """Stream incremental SSE drafts with 8s heartbeats and disconnect cancellation."""
    request_id = get_request_id()
    model = settings.stream_model
    user_prompt = build_stream_user_prompt(
        body.text, customer_name=body.customer_name, tone=body.tone
    )
    est_tokens = estimate_tokens(STREAM_SYSTEM_INSTRUCTION + user_prompt)

    # Acquire admission before flushing HTTP 200 headers so backpressure returns clean HTTP 429
    admission_ctx = admission_gate.acquire(est_tokens)
    lease = await admission_ctx.__aenter__()

    async def event_generator() -> AsyncIterator[str]:
        total_chars = 0
        input_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        finish_reason = "STOP"
        disconnected = False
        stream_iter = None
        next_task: asyncio.Task[Any] | None = None

        try:
            yield _sse_event("metadata", {"request_id": request_id, "model": model})

            stream_iter = llm_client.stream_text(
                model=model,
                system_instruction=STREAM_SYSTEM_INSTRUCTION,
                user_prompt=user_prompt,
            ).__aiter__()

            while True:
                if await request.is_disconnected():
                    disconnected = True
                    logger.info(
                        "Client disconnected; aborting upstream SSE stream",
                        extra={"event": "sse_client_disconnected", "model": model},
                    )
                    break

                if next_task is None:
                    next_task = asyncio.create_task(stream_iter.__anext__())

                done, _ = await asyncio.wait(
                    {next_task},
                    timeout=settings.stream_heartbeat_interval_s,
                )

                if not done:
                    # Emit SSE comment heartbeat without cancelling the underlying __anext__ task
                    yield ": keep-alive\n\n"
                    continue

                completed = next_task
                next_task = None
                try:
                    chunk = completed.result()
                except StopAsyncIteration:
                    break

                if await request.is_disconnected():
                    disconnected = True
                    logger.info(
                        "Client disconnected after chunk; aborting upstream SSE stream",
                        extra={"event": "sse_client_disconnected", "model": model},
                    )
                    break

                if chunk.text:
                    total_chars += len(chunk.text)
                    yield _sse_event("delta", {"text": chunk.text})

                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
                if chunk.input_tokens:
                    input_tokens = chunk.input_tokens
                if chunk.cached_tokens:
                    cached_tokens = chunk.cached_tokens
                if chunk.output_tokens:
                    output_tokens = chunk.output_tokens

            if not disconnected:
                lease.record_success()
                yield _sse_event(
                    "done",
                    {"finish_reason": finish_reason, "total_chars": total_chars},
                )
        except asyncio.CancelledError:
            disconnected = True
            logger.warning(
                "SSE generator cancelled",
                extra={"event": "sse_cancelled", "model": model},
            )
            raise
        except TriageServiceError as exc:
            status_code = getattr(exc, "upstream_status", None)
            if status_code in (429, 503):
                lease.record_throttle()
            yield _sse_event(
                "error",
                {
                    "error_code": exc.error_code,
                    "message": exc.message,
                    "request_id": request_id,
                },
            )
        except Exception as exc:
            logger.exception(
                "Unexpected failure during SSE streaming",
                extra={"event": "sse_unexpected_error", "error": str(exc)},
            )
            yield _sse_event(
                "error",
                {
                    "error_code": "STREAM_INTERNAL_ERROR",
                    "message": "Upstream stream interrupted.",
                    "request_id": request_id,
                },
            )
        finally:
            if next_task is not None and not next_task.done():
                next_task.cancel()
                with contextlib.suppress(BaseException, asyncio.CancelledError):
                    await next_task

            if stream_iter is not None and hasattr(stream_iter, "aclose"):
                with contextlib.suppress(Exception):
                    await stream_iter.aclose()

            await admission_ctx.__aexit__(None, None, None)

            logger.info(
                "SSE stream finished",
                extra={
                    "event": "sse_completed",
                    "model": model,
                    "total_chars": total_chars,
                    "input_tokens": input_tokens,
                    "cached_tokens": cached_tokens,
                    "output_tokens": output_tokens,
                    "disconnected": disconnected,
                },
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
