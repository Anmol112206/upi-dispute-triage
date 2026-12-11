"""FastAPI async integration tests covering 200, 422, 429, 502, 503, 504, SSE & evals."""

from __future__ import annotations

import asyncio
import json

import httpx
from evals.run_benchmark import aggregate_variant_scores, load_dataset, score_prediction
from fastapi import FastAPI
from tests.conftest import FakeLLMClient

from upi_triage.api.deps import (
    get_admission_gate,
    get_app_settings,
    get_coalescer,
    get_db_session,
    get_llm_client,
    get_pipeline,
    get_repository,
    get_session_factory,
)
from upi_triage.core.admission import AdaptiveAdmissionController
from upi_triage.core.coalescer import SingleflightCoalescer
from upi_triage.core.config import Settings
from upi_triage.core.errors import (
    BackpressureLimitError,
    PermanentProviderError,
    TransientProviderError,
    UpstreamTimeoutError,
)
from upi_triage.db.repository import TriageRepository
from upi_triage.llm.client import StreamChunk
from upi_triage.llm.pipeline import LLMResponse, TriagePipeline
from upi_triage.main import create_app


def _build_test_app(
    settings: Settings,
    fake_client: FakeLLMClient,
    session_factory,
    admission_gate: AdaptiveAdmissionController | None = None,
) -> FastAPI:
    app = create_app(settings)
    gate = admission_gate or AdaptiveAdmissionController.from_settings(settings)
    coalescer = SingleflightCoalescer()
    repo = TriageRepository()
    pipeline = TriagePipeline(client=fake_client, settings=settings, admission_gate=gate)

    async def override_db_session():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_llm_client] = lambda: fake_client
    app.dependency_overrides[get_admission_gate] = lambda: gate
    app.dependency_overrides[get_coalescer] = lambda: coalescer
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_session_factory] = lambda: session_factory
    app.dependency_overrides[get_db_session] = override_db_session
    return app


def _sample_triage_json(quote: str = "Paid Rs 5500 UTR 412345678901") -> str:
    return json.dumps(
        {
            "category": "UPI_DEBIT_NOT_CREDITED",
            "priority": "HIGH",
            "sentiment": "URGENT",
            "amount_inr": 5500.0,
            "utr_number": "412345678901",
            "order_id": "ORD-889",
            "merchant_vpa": "store@okicici",
            "requires_human_escalation": True,
            "evidence_quote": quote,
            "summary": "Debited INR 5500 with UTR 412345678901; escalated.",
        }
    )


async def test_health_ready_and_metrics_endpoints(
    test_settings: Settings, sqlite_session_factory
) -> None:
    app = _build_test_app(test_settings, FakeLLMClient(), sqlite_session_factory)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        r_health = await client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok", "env": "development"}
        assert "X-Request-ID" in r_health.headers
        assert r_health.headers["access-control-allow-origin"] == "http://localhost:3000"

        r_ready = await client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json() == {"status": "ready", "database": "ok"}

        # Simulate DB down on /ready -> 503
        class DownRepo(TriageRepository):
            async def check_ready(self, session, timeout_s: float = 2.0) -> bool:
                return False

        app.dependency_overrides[get_repository] = lambda: DownRepo()
        r_down = await client.get("/ready")
        assert r_down.status_code == 503


async def test_extract_200_idempotency_coalescing_and_metrics(
    test_settings: Settings, sqlite_session_factory
) -> None:
    fake_client = FakeLLMClient(
        delay_s=0.03,
        json_responses=[
            LLMResponse(
                text=_sample_triage_json(),
                finish_reason="STOP",
                input_tokens=1000,
                cached_tokens=800,
                output_tokens=110,
                model=test_settings.tier1_model,
            )
        ],
    )
    app = _build_test_app(test_settings, fake_client, sqlite_session_factory)
    payload = {
        "text": "Paid Rs 5500 UTR 412345678901 to store@okicici order ORD-889 failed.",
        "customer_tier": "standard",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 5 concurrent identical requests -> coalesced into 1 LLM call
        responses = await asyncio.gather(
            *[
                client.post(
                    "/v1/triage/extract",
                    json=payload,
                    headers={"Idempotency-Key": "burst-key-1"},
                )
                for _ in range(5)
            ]
        )
        assert all(r.status_code == 200 for r in responses)
        assert len(fake_client.json_calls) == 1
        assert max(int(r.headers["X-Coalesced-Waiters"]) for r in responses) == 4
        assert responses[0].headers["X-Input-Tokens"] == "1000"
        assert responses[0].headers["X-Cached-Tokens"] == "800"
        assert responses[0].headers["X-Output-Tokens"] == "110"

        # Subsequent replay hits L2 PostgreSQL idempotency without LLM call
        replay = await client.post(
            "/v1/triage/extract",
            json=payload,
            headers={"Idempotency-Key": "burst-key-1"},
        )
        assert replay.status_code == 200
        assert replay.headers["X-Idempotency-Hit"] == "true"
        assert len(fake_client.json_calls) == 1

        metrics = (await client.get("/v1/metrics/summary")).json()
        assert metrics["total_extractions"] == 1
        assert metrics["coalesced_requests"] == 4
        assert metrics["prefix_cache_hit_pct"] == 80.0


async def test_extract_error_mappings_422_429_502_503_504(
    test_settings: Settings, sqlite_session_factory
) -> None:
    valid_body = {
        "text": "Paid Rs 5500 UTR 412345678901 to store@okicici order ORD-889 failed.",
        "customer_tier": "standard",
    }

    # 1. 422 Validation error (extra key)
    app_422 = _build_test_app(test_settings, FakeLLMClient(), sqlite_session_factory)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_422), base_url="http://testserver"
    ) as client:
        r_422 = await client.post("/v1/triage/extract", json={**valid_body, "extra": 1})
        assert r_422.status_code == 422

    # 2. 429 Backpressure
    app_429 = _build_test_app(
        test_settings,
        FakeLLMClient(json_responses=[BackpressureLimitError()]),
        sqlite_session_factory,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_429), base_url="http://testserver"
    ) as client:
        r_429 = await client.post("/v1/triage/extract", json=valid_body)
        assert r_429.status_code == 429
        assert r_429.json()["error_code"] == "MODEL_RATE_LIMITED"
        assert r_429.headers["Retry-After"] == "2"

    # 3. 502 Permanent provider error
    app_502 = _build_test_app(
        test_settings,
        FakeLLMClient(json_responses=[PermanentProviderError("bad key")]),
        sqlite_session_factory,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_502), base_url="http://testserver"
    ) as client:
        r_502 = await client.post("/v1/triage/extract", json=valid_body)
        assert r_502.status_code == 502
        assert r_502.json()["error_code"] == "UPSTREAM_PROVIDER_ERROR"

    # 4. 503 Transient provider error after retries
    app_503 = _build_test_app(
        test_settings,
        FakeLLMClient(json_responses=[TransientProviderError("503 overloaded")]),
        sqlite_session_factory,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_503), base_url="http://testserver"
    ) as client:
        r_503 = await client.post("/v1/triage/extract", json=valid_body)
        assert r_503.status_code == 503
        assert r_503.json()["error_code"] == "UPSTREAM_SERVICE_UNAVAILABLE"

    # 5. 504 Upstream timeout after retries
    app_504 = _build_test_app(
        test_settings,
        FakeLLMClient(json_responses=[UpstreamTimeoutError("read timeout")]),
        sqlite_session_factory,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_504), base_url="http://testserver"
    ) as client:
        r_504 = await client.post("/v1/triage/extract", json=valid_body)
        assert r_504.status_code == 504
        assert r_504.json()["error_code"] == "UPSTREAM_TIMEOUT"


async def test_sse_stream_delivers_deltas_heartbeats_and_error_frame(
    test_settings: Settings, sqlite_session_factory
) -> None:
    fake_client = FakeLLMClient(
        stream_chunk_delay_s=0.07,  # > 0.05s heartbeat interval triggers ': keep-alive'
        stream_chunks=[
            StreamChunk(text="Dear Aarav, ", input_tokens=200, cached_tokens=150, output_tokens=5),
            StreamChunk(text="we are verifying your UTR.", finish_reason="STOP", output_tokens=12),
        ],
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=2)
    app = _build_test_app(test_settings, fake_client, sqlite_session_factory, admission_gate=gate)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        raw_lines: list[str] = []
        async with client.stream(
            "POST",
            "/v1/triage/stream",
            json={
                "text": "Paid Rs 1500 via UPI and order failed, UTR 412345678901.",
                "customer_name": "Aarav",
                "tone": "empathetic",
            },
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["cache-control"] == "no-cache"
            assert resp.headers["x-accel-buffering"] == "no"
            async for line in resp.aiter_lines():
                if line:
                    raw_lines.append(line)

        joined = "\n".join(raw_lines)
        assert "event: metadata" in joined
        assert ": keep-alive" in joined
        assert "event: delta" in joined
        assert "Dear Aarav, " in joined
        assert "event: done" in joined
        # Admission slot released cleanly
        assert gate.active_count == 0
        assert fake_client.stream_closed is True

    # Test mid-stream upstream error after 200 headers flushed -> emits event: error
    err_client = FakeLLMClient(
        stream_chunks=[
            StreamChunk(text="Partial draft "),
            TransientProviderError("stream interrupted"),
        ]
    )
    app_err = _build_test_app(
        test_settings, err_client, sqlite_session_factory, admission_gate=gate
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_err), base_url="http://testserver"
    ) as client:
        lines_err: list[str] = []
        async with client.stream(
            "POST",
            "/v1/triage/stream",
            json={"text": "Paid Rs 1500 via UPI and order failed, UTR 412345678901."},
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line:
                    lines_err.append(line)

        joined_err = "\n".join(lines_err)
        assert "event: error" in joined_err
        assert "UPSTREAM_SERVICE_UNAVAILABLE" in joined_err
        assert gate.active_count == 0


async def test_sse_stream_disconnect_closes_upstream_and_releases_slot(
    test_settings: Settings, sqlite_session_factory
) -> None:
    slow_client = FakeLLMClient(
        stream_chunk_delay_s=0.02,
        stream_chunks=[
            StreamChunk(text="chunk1 "),
            StreamChunk(text="chunk2 "),
            StreamChunk(text="chunk3 "),
            StreamChunk(text="chunk4", finish_reason="STOP"),
        ],
    )
    gate = AdaptiveAdmissionController(tpm_budget=100_000, initial_concurrency=2)
    app = _build_test_app(
        test_settings, slow_client, sqlite_session_factory, admission_gate=gate
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client, client.stream(
        "POST",
        "/v1/triage/stream",
        json={"text": "Paid Rs 1500 via UPI and order failed, UTR 412345678901."},
    ) as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if "chunk1" in line:
                break

    assert slow_client.stream_closed is True
    assert gate.active_count == 0


async def test_benchmark_concurrency_stress_runner_against_asgi(
    test_settings: Settings, sqlite_session_factory
) -> None:
    from evals.run_benchmark import run_concurrency_stress_test

    class StressFakeClient(FakeLLMClient):
        async def generate_json(
            self, *, model: str, system_instruction: str, user_prompt: str, response_schema=None
        ) -> LLMResponse:
            await asyncio.sleep(0.15)
            self.json_calls.append({"model": model})
            return LLMResponse(
                text=json.dumps(
                    {
                        "category": "UPI_DEBIT_NOT_CREDITED",
                        "priority": "HIGH",
                        "sentiment": "URGENT",
                        "amount_inr": 5400.0,
                        "utr_number": "499988887777",
                        "order_id": "STRESS-101",
                        "merchant_vpa": "merchant@okicici",
                        "requires_human_escalation": True,
                        "evidence_quote": "Paid Rs 5400 via PhonePe to merchant@okicici",
                        "summary": "High value debit escalation.",
                    }
                ),
                finish_reason="STOP",
                input_tokens=900,
                cached_tokens=700,
                output_tokens=100,
                model=test_settings.tier1_model,
            )

    stress_client = StressFakeClient()
    app = _build_test_app(test_settings, stress_client, sqlite_session_factory)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        stress_report = await run_concurrency_stress_test(
            client, concurrency=20, run_tag="test"
        )
    assert stress_report["success_count"] == 20
    assert stress_report["observed_max_coalesced_waiters"] == 19
    assert stress_report["singleflight_verified"] is True
    assert len(stress_client.json_calls) == 1


def test_eval_dataset_has_30_examples_and_scoring_works() -> None:
    dataset = load_dataset()
    assert len(dataset) == 30
    splits = {}
    for row in dataset:
        splits[row["split"]] = splits.get(row["split"], 0) + 1
    assert splits == {
        "normal_english": 15,
        "hinglish_edge": 10,
        "ambiguous_null_utr": 5,
    }

    sample = dataset[0]
    score = score_prediction(
        sample,
        sample["expected"],
        status_code=200,
        latency_ms=120.0,
    )
    summary = aggregate_variant_scores("unit_check", [score])
    assert summary["overall_field_accuracy_pct"] == 100.0
    assert summary["null_utr_hallucination_rate_pct"] == 0.0
