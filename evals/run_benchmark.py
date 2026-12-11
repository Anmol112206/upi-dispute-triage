"""4-way ablation & Singleflight concurrency benchmark runner for UPI Dispute Triage."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DATASET_PATH = Path(__file__).parent / "dataset_v1.jsonl"
DEFAULT_REPORT_PATH = Path(__file__).parent / "results" / "benchmark_report.json"


@dataclass(slots=True)
class ExampleScore:
    example_id: str
    status_code: int
    latency_ms: float
    category_match: bool
    amount_match: bool
    utr_match: bool
    escalation_match: bool
    null_utr_hallucinated: bool
    escalated: bool
    repair_attempts: int


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    """Load JSONL ground-truth dataset."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def percentile(values: list[float], q: float) -> float:
    """Compute linear-interpolated percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def score_prediction(
    example: dict[str, Any],
    prediction: dict[str, Any] | None,
    *,
    status_code: int,
    latency_ms: float,
    escalated: bool = False,
    repair_attempts: int = 0,
) -> ExampleScore:
    """Score a single model extraction against ground-truth expected fields."""
    expected = example["expected"]
    if status_code != 200 or prediction is None:
        return ExampleScore(
            example_id=example["id"],
            status_code=status_code,
            latency_ms=latency_ms,
            category_match=False,
            amount_match=False,
            utr_match=False,
            escalation_match=False,
            null_utr_hallucinated=False,
            escalated=escalated,
            repair_attempts=repair_attempts,
        )

    exp_amt = expected["amount_inr"]
    pred_amt = prediction.get("amount_inr")
    if exp_amt is None:
        amount_match = pred_amt is None
    else:
        amount_match = pred_amt is not None and abs(float(pred_amt) - float(exp_amt)) < 0.01

    exp_utr = expected["utr_number"]
    pred_utr = prediction.get("utr_number")
    utr_match = pred_utr == exp_utr
    null_utr_hallucinated = exp_utr is None and pred_utr is not None

    return ExampleScore(
        example_id=example["id"],
        status_code=status_code,
        latency_ms=latency_ms,
        category_match=prediction.get("category") == expected["category"],
        amount_match=amount_match,
        utr_match=utr_match,
        escalation_match=(
            prediction.get("requires_human_escalation")
            == expected["requires_human_escalation"]
        ),
        null_utr_hallucinated=null_utr_hallucinated,
        escalated=escalated,
        repair_attempts=repair_attempts,
    )


def aggregate_variant_scores(name: str, scores: list[ExampleScore]) -> dict[str, Any]:
    """Compute aggregate accuracy, hallucination rate, and latency metrics."""
    total = len(scores)
    if total == 0:
        return {"variant": name, "total_examples": 0}

    latencies = [s.latency_ms for s in scores]
    null_utr_cases = [
        s for s in scores if s.example_id.startswith("null_")
    ]
    hallucinations = sum(1 for s in scores if s.null_utr_hallucinated)

    cat_acc = sum(1 for s in scores if s.category_match) / total
    amt_acc = sum(1 for s in scores if s.amount_match) / total
    utr_acc = sum(1 for s in scores if s.utr_match) / total
    esc_acc = sum(1 for s in scores if s.escalation_match) / total
    field_acc = (cat_acc + amt_acc + utr_acc + esc_acc) / 4.0

    return {
        "variant": name,
        "total_examples": total,
        "success_count": sum(1 for s in scores if s.status_code == 200),
        "category_accuracy_pct": round(cat_acc * 100, 2),
        "amount_accuracy_pct": round(amt_acc * 100, 2),
        "utr_accuracy_pct": round(utr_acc * 100, 2),
        "escalation_accuracy_pct": round(esc_acc * 100, 2),
        "overall_field_accuracy_pct": round(field_acc * 100, 2),
        "null_utr_hallucination_rate_pct": round(
            (hallucinations / max(1, len(null_utr_cases))) * 100, 2
        ),
        "escalation_rate_pct": round(
            (sum(1 for s in scores if s.escalated) / total) * 100, 2
        ),
        "repair_rate_pct": round(
            (sum(1 for s in scores if s.repair_attempts > 0) / total) * 100, 2
        ),
        "p50_latency_ms": round(percentile(latencies, 0.50), 2),
        "p95_latency_ms": round(percentile(latencies, 0.95), 2),
    }


async def run_variant(
    client: httpx.AsyncClient,
    dataset: list[dict[str, Any]],
    *,
    name: str,
    enable_repair: bool,
    enable_cascade: bool,
    run_tag: str,
) -> dict[str, Any]:
    scores: list[ExampleScore] = []
    for row in dataset:
        t0 = time.perf_counter()
        resp = await client.post(
            "/v1/triage/extract",
            params={
                "enable_repair": str(enable_repair).lower(),
                "enable_cascade": str(enable_cascade).lower(),
            },
            headers={"Idempotency-Key": f"bench-{run_tag}-{name}-{row['id']}"},
            json={"text": row["text"], "customer_tier": row["customer_tier"]},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        pred = resp.json() if resp.status_code == 200 else None
        scores.append(
            score_prediction(
                row,
                pred,
                status_code=resp.status_code,
                latency_ms=elapsed_ms,
                escalated=resp.headers.get("X-Escalated") == "true",
                repair_attempts=int(resp.headers.get("X-Repair-Attempts", "0")),
            )
        )
    return aggregate_variant_scores(name, scores)


async def run_concurrency_stress_test(
    client: httpx.AsyncClient,
    *,
    concurrency: int = 20,
    run_tag: str,
) -> dict[str, Any]:
    """Send N concurrent identical requests and verify Singleflight coalescing."""
    dispute_text = (
        f"[stress-{run_tag}] Paid Rs 5400 via PhonePe to merchant@okicici for order "
        "STRESS-101. Amount debited from HDFC account, order failed. UTR 499988887777."
    )

    async def _one(idx: int) -> httpx.Response:
        return await client.post(
            "/v1/triage/extract",
            headers={"Idempotency-Key": f"stress-{run_tag}-{idx}"},
            json={"text": dispute_text, "customer_tier": "standard"},
        )

    t0 = time.perf_counter()
    responses = await asyncio.gather(*[_one(i) for i in range(concurrency)])
    wall_ms = round((time.perf_counter() - t0) * 1000, 2)

    waiter_counts = [int(r.headers.get("X-Coalesced-Waiters", "0")) for r in responses]
    max_coalesced_waiters = max(waiter_counts) if waiter_counts else 0
    success_count = sum(1 for r in responses if r.status_code == 200)

    return {
        "concurrent_requests": concurrency,
        "success_count": success_count,
        "observed_max_coalesced_waiters": max_coalesced_waiters,
        "singleflight_verified": max_coalesced_waiters == concurrency - 1,
        "wall_time_ms": wall_ms,
    }


async def run_benchmark(base_url: str, report_path: Path) -> dict[str, Any]:
    dataset = load_dataset()
    run_tag = str(int(time.time()))

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=60.0) as client:
        before_metrics = (await client.get("/v1/metrics/summary")).json()

        baseline = await run_variant(
            client,
            dataset,
            name="baseline_small_only",
            enable_repair=False,
            enable_cascade=False,
            run_tag=run_tag,
        )
        variant_b = await run_variant(
            client,
            dataset,
            name="variant_b_small_plus_repair",
            enable_repair=True,
            enable_cascade=False,
            run_tag=run_tag,
        )
        variant_c = await run_variant(
            client,
            dataset,
            name="variant_c_full_pipeline",
            enable_repair=True,
            enable_cascade=True,
            run_tag=run_tag,
        )
        stress = await run_concurrency_stress_test(client, concurrency=20, run_tag=run_tag)
        after_metrics = (await client.get("/v1/metrics/summary")).json()

    extractions_delta = max(
        1,
        int(after_metrics["total_extractions"]) - int(before_metrics["total_extractions"]),
    )
    cost_delta = max(
        0.0,
        float(after_metrics["total_cost_inr"]) - float(before_metrics["total_cost_inr"]),
    )

    report = {
        "target_url": base_url,
        "dataset_size": len(dataset),
        "ablation_results": [baseline, variant_b, variant_c],
        "stress_test": stress,
        "metrics_summary_snapshot": after_metrics,
        "estimated_cost_per_1000_disputes_inr": round(
            (cost_delta / extractions_delta) * 1000.0, 4
        ),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way UPI Triage ablation benchmark.")
    parser.add_argument("--url", required=True, help="Deployed or local API base URL.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_PATH),
        help="Path to write benchmark_report.json",
    )
    args = parser.parse_args()
    report = asyncio.run(run_benchmark(args.url, Path(args.output)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
