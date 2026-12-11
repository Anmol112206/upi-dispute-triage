"""Async Google GenAI provider adapter with explicit httpx timeouts and error classification."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from upi_triage.core.config import Settings
from upi_triage.core.errors import (
    PermanentProviderError,
    TransientProviderError,
    UpstreamTimeoutError,
)
from upi_triage.llm.retry import TRANSIENT_HTTP_STATUS_CODES
from upi_triage.schemas.triage import DisputeTriageResult

logger = logging.getLogger("upi_triage.llm.client")


@dataclass(slots=True)
class StreamChunk:
    """Normalized incremental chunk from upstream model streaming."""

    text: str
    finish_reason: str | None = None
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0


def _extract_finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "UNKNOWN"
    raw = getattr(candidates[0], "finish_reason", None)
    if raw is None:
        return "UNKNOWN"
    value = getattr(raw, "value", None) or str(raw)
    # Normalize strings like "FinishReason.STOP" -> "STOP"
    return str(value).split(".")[-1].upper()


def _extract_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached_tokens = int(getattr(usage, "cached_content_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return input_tokens, cached_tokens, output_tokens


def classify_provider_exception(
    exc: Exception, *, retry_after_s: int = 2
) -> Exception:
    """Map httpx / google-genai exceptions to domain TriageServiceError subclasses."""
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamTimeoutError(
            f"Upstream LLM request timed out: {exc}",
            retry_after_s=retry_after_s,
        )

    if isinstance(exc, genai_errors.APIError):
        code = int(getattr(exc, "code", 0) or 0)
        message = getattr(exc, "message", None) or str(exc)
        if code in TRANSIENT_HTTP_STATUS_CODES:
            err = TransientProviderError(
                f"Upstream model returned transient status {code}: {message}",
                retry_after_s=retry_after_s,
            )
            err.upstream_status = code  # type: ignore[attr-defined]
            return err
        return PermanentProviderError(
            f"Upstream model rejected request with status {code}: {message}"
        )

    if isinstance(exc, httpx.HTTPError):
        return TransientProviderError(
            f"Upstream HTTP transport error: {exc}",
            retry_after_s=retry_after_s,
        )

    return PermanentProviderError(f"Unexpected upstream provider error: {exc}")


def to_gemini_response_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic v2 JSON schema into a Gemini OpenAPI-3.0-compatible dict.

    Gemini's `types.Schema` validates with `extra="forbid"` and rejects JSON Schema
    Draft 2020-12 keys like `exclusiveMinimum`/`exclusiveMaximum`, and the Gemini
    Developer API rejects `additionalProperties`. Local Pydantic validation on
    `DisputeTriageResult` still enforces `gt=0` and `extra="forbid"`.
    """
    schema = model_cls.model_json_schema()

    def _sanitize(node: Any) -> None:
        if isinstance(node, dict):
            if "exclusiveMinimum" in node:
                ex_min = node.pop("exclusiveMinimum")
                if isinstance(ex_min, int | float):
                    node.setdefault("minimum", ex_min)
            if "exclusiveMaximum" in node:
                ex_max = node.pop("exclusiveMaximum")
                if isinstance(ex_max, int | float):
                    node.setdefault("maximum", ex_max)
            node.pop("additionalProperties", None)
            for value in node.values():
                _sanitize(value)
        elif isinstance(node, list):
            for item in node:
                _sanitize(item)

    _sanitize(schema)
    return schema


def build_thinking_config(model: str, budget: int | None) -> types.ThinkingConfig | None:
    """Build model-appropriate ThinkingConfig.

    - Gemini 2.5 models accept `thinking_budget` (int tokens; Pro models disallow 0).
    - Gemini 3+ / 4+ models use `thinking_level` (`MINIMAL`/`LOW`/`MEDIUM`/`HIGH`)
      and reject `thinking_budget=0` with HTTP 400 INVALID_ARGUMENT.
    - Other/unknown models omit `thinking_config` to avoid 400 errors.
    """
    if budget is None or budget < 0:
        return None

    lower = model.lower()
    if "gemini-2.5" in lower:
        if budget == 0 and "-pro" in lower:
            logger.warning(
                "Skipping thinking_budget=0 for Pro model that requires thinking enabled",
                extra={"event": "thinking_budget_skipped", "model": model},
            )
            return None
        return types.ThinkingConfig(thinking_budget=budget)

    if "gemini-3" in lower or "gemini-4" in lower:
        if budget == 0:
            level = "MINIMAL"
        elif budget <= 512:
            level = "LOW"
        elif budget <= 2048:
            level = "MEDIUM"
        else:
            level = "HIGH"
        # Some Pro models do not support MINIMAL; clamp to LOW for -pro
        if "-pro" in lower and level == "MINIMAL":
            level = "LOW"
        return types.ThinkingConfig(thinking_level=level)

    return None


class GeminiClient:
    """Async Gemini client with injected httpx timeouts and disabled SDK auto-retries."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        timeout = httpx.Timeout(
            connect=settings.llm_connect_timeout_s,
            read=settings.llm_read_timeout_s,
            write=settings.llm_write_timeout_s,
            pool=settings.llm_pool_timeout_s,
        )
        self._httpx_client = httpx.AsyncClient(timeout=timeout)
        http_options = types.HttpOptions(
            httpx_async_client=self._httpx_client,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._client = genai.Client(
            api_key=settings.get_gemini_api_key(),
            http_options=http_options,
        )

    def _thinking_config_for_extract_model(self, model: str) -> types.ThinkingConfig | None:
        if model == self._settings.tier1_model:
            return build_thinking_config(model, self._settings.tier1_thinking_budget)
        if model == self._settings.tier2_model:
            return build_thinking_config(model, self._settings.tier2_thinking_budget)
        return None

    async def generate_json(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[DisputeTriageResult] | None = None,
    ):
        """Generate structured JSON from Gemini without SDK auto-retries."""
        from upi_triage.llm.pipeline import LLMResponse

        gemini_schema = (
            to_gemini_response_schema(response_schema)
            if response_schema is not None
            else None
        )
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self._settings.llm_extract_temperature,
            response_mime_type="application/json",
            response_schema=gemini_schema,
            thinking_config=self._thinking_config_for_extract_model(model),
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
        except Exception as exc:
            raise classify_provider_exception(
                exc, retry_after_s=self._settings.error_retry_after_s
            ) from exc

        text = getattr(response, "text", None) or ""
        finish_reason = _extract_finish_reason(response)
        input_tokens, cached_tokens, output_tokens = _extract_usage(response)
        return LLMResponse(
            text=text,
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            model=model,
        )

    async def stream_text(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
    ) -> AsyncIterator[StreamChunk]:
        """Stream text chunks from Gemini async API."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self._settings.llm_stream_temperature,
            thinking_config=build_thinking_config(
                model, self._settings.stream_thinking_budget
            ),
        )
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=model,
                contents=user_prompt,
                config=config,
            )
            async for chunk in stream:
                text = getattr(chunk, "text", None) or ""
                finish_reason = _extract_finish_reason(chunk)
                in_tok, cached_tok, out_tok = _extract_usage(chunk)
                yield StreamChunk(
                    text=text,
                    finish_reason=finish_reason if finish_reason != "UNKNOWN" else None,
                    input_tokens=in_tok,
                    cached_tokens=cached_tok,
                    output_tokens=out_tok,
                )
        except Exception as exc:
            raise classify_provider_exception(
                exc, retry_after_s=self._settings.error_retry_after_s
            ) from exc

    async def aclose(self) -> None:
        """Close underlying async HTTP resources cleanly."""
        try:
            if hasattr(self._client.aio, "aclose"):
                await self._client.aio.aclose()
        finally:
            await self._httpx_client.aclose()
