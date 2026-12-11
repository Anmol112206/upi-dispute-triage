"""Automated live smoke test for deployed or local UPI Dispute Triage Engine."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import httpx


async def run_smoke_test(base_url: str) -> int:
    base = base_url.rstrip("/")
    async with httpx.AsyncClient(base_url=base, timeout=30.0) as client:
        # 1. Liveness
        r_health = await client.get("/health")
        assert r_health.status_code == 200, (
            f"/health failed: {r_health.status_code} {r_health.text}"
        )
        print("[PASS] GET /health:", r_health.json())

        # 2. Readiness
        r_ready = await client.get("/ready")
        assert r_ready.status_code == 200, f"/ready failed: {r_ready.status_code} {r_ready.text}"
        print("[PASS] GET /ready:", r_ready.json())

        # 3. Structured extraction
        payload = {
            "text": (
                "Paid Rs 6200 via PhonePe to flipkart@axisbank for order FK-77412. "
                "Amount was debited from HDFC account but order failed. UTR 419988776655."
            ),
            "customer_tier": "standard",
        }
        r_ext = await client.post(
            "/v1/triage/extract",
            json=payload,
            headers={"Idempotency-Key": "smoke-test-key-001"},
        )
        assert r_ext.status_code == 200, (
            f"/v1/triage/extract failed: {r_ext.status_code} {r_ext.text}"
        )
        data = r_ext.json()
        assert data["category"] == "UPI_DEBIT_NOT_CREDITED"
        assert data["requires_human_escalation"] is True
        print("[PASS] POST /v1/triage/extract:", json.dumps(data))

        # 4. SSE stream
        stream_payload = {
            "text": payload["text"],
            "customer_name": "Aarav",
            "tone": "empathetic",
        }
        events: list[str] = []
        async with client.stream("POST", "/v1/triage/stream", json=stream_payload) as r_stream:
            assert r_stream.status_code == 200, f"/v1/triage/stream failed: {r_stream.status_code}"
            async for line in r_stream.aiter_lines():
                if line.startswith("event: "):
                    events.append(line[len("event: ") :])
        assert "metadata" in events and "done" in events, f"Missing SSE events: {events}"
        print("[PASS] POST /v1/triage/stream events:", events)

        # 5. Metrics summary
        r_metrics = await client.get("/v1/metrics/summary")
        assert r_metrics.status_code == 200, f"/v1/metrics/summary failed: {r_metrics.status_code}"
        print("[PASS] GET /v1/metrics/summary:", r_metrics.json())

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test UPI Dispute Triage API.")
    parser.add_argument(
        "--url",
        default=os.environ.get("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Target base URL (defaults to API_BASE_URL or http://127.0.0.1:8000)",
    )
    args = parser.parse_args()
    try:
        code = asyncio.run(run_smoke_test(args.url))
    except Exception as exc:
        print(f"[FAIL] Smoke test error: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
