# UPI Dispute Triage Engine (`upi-dispute-triage`)

A concurrent, resilient, self-verifying FastAPI backend for triaging unstructured UPI payment disputes (English, Hinglish, and bank SMS dumps), streaming policy-compliant customer response drafts over SSE, and persisting idempotent audit & telemetry records in PostgreSQL.

---

## Architecture Overview

```text
Client / Webhook
      │
      ├──► GET  /health, /ready, /v1/metrics/summary
      ├──► POST /v1/triage/stream  ──► SSE Stream (Heartbeats + Deltas + Telemetry)
      └──► POST /v1/triage/extract
                 │
                 ▼
      [1. Pydantic Input Guardrails & SHA-256 Fingerprinting]
                 │
                 ▼
      [2. Two-Tier Deduplication: L2 Postgres Idempotency ──► L1 Singleflight Future Map]
                 │ (miss)
                 ▼
      [3. Token-Aware TPM Bucket + AIMD Adaptive Concurrency Gate]
                 │
                 ▼
      [4. FrugalGPT Stage 1: Fast Model (Prefix-Cache-Optimized Prompt)]
                 │
                 ▼
      [5. Deterministic Gate: Schema + Escalation Rules + Evidence Grounding]
                 ├──► Validation/Grounding Failure ──► [1-Step Self-Refine Repair Loop]
                 └──► Still Invalid / Non-STOP     ──► [FrugalGPT Tier 2 Escalation]
                 │
                 ▼
      [6. Idempotent PostgreSQL Write (INSERT ... ON CONFLICT DO NOTHING)]
```

### Key Engineering Features

- **Strict Data & Business Contracts (`src/upi_triage/schemas/triage.py`):** Enforces `extra="forbid"` on request payloads, 12-digit numeric UTR validation (`^\d{12}$`), and mandatory human escalation for `FRAUD_UNAUTHORIZED` or `UPI_DEBIT_NOT_CREDITED` disputes with `amount_inr >= 5000`.
- **Deterministic Evidence Grounding (`src/upi_triage/core/verifier.py`):** Normalizes Unicode, casing, punctuation, and whitespace in `< 1 ms` at ₹0 token cost to reject fabricated `evidence_quote` values.
- **Self-Refine + FrugalGPT Cascade (`src/upi_triage/llm/pipeline.py`):** Executes at most 1 validation-guided repair call on Tier 1 (`TIER1_MODEL`) before escalating failed or truncated outputs to Tier 2 (`TIER2_MODEL`).
- **Singleflight Coalescing (`src/upi_triage/core/coalescer.py`):** Deduplicates concurrent identical requests via `asyncio.Future` + `asyncio.shield()` keyed by SHA-256 `(prompt_version, normalized_text)`.
- **TPM Bucket + AIMD Backpressure (`src/upi_triage/core/admission.py`):** Tracks token-per-minute budget alongside an AIMD concurrency window (starts at `6`, `+1` per `10` consecutive successes up to `16`, halves down to `MIN_CONCURRENCY=2` on `429`/`503`) and sheds excess load after `ADMISSION_WAIT_TIMEOUT_S` (`5.0s` default) with `HTTP 429` + `Retry-After`.
- **SSE Streaming (`src/upi_triage/api/stream.py`):** Emits `metadata`, `delta`, `done`, and `error` JSON frames with `: keep-alive` comment heartbeats every `8s` and immediate upstream cancellation on `request.is_disconnected()`.
- **Non-Blocking Persistence & SQL Analytics (`src/upi_triage/db/repository.py`):** Acquires pooled `AsyncSession` instances only outside LLM network waits and computes `PERCENTILE_CONT(0.50/0.95)`, escalation %, repair recovery %, cache hit %, and INR spend directly in PostgreSQL.

---

## Project Structure

```text
.
├── src/upi_triage/
│   ├── api/            # FastAPI routes (/health, /ready, /v1/metrics/summary, /extract, /stream)
│   ├── core/           # Settings, JSON logging, domain errors, verifier, coalescer, AIMD gate
│   ├── db/             # Async SQLAlchemy engine, ORM model, idempotent repository & SQL analytics
│   ├── llm/            # Gemini async client, jittered retry engine, Self-Refine + cascade pipeline
│   ├── prompts/        # Prefix-cache-optimized system prompts & XML delimiter sanitization
│   ├── schemas/        # Pydantic v2 request/response contracts
│   └── main.py         # FastAPI app factory & lifespan management
├── tests/              # Offline unit & async ASGI integration test suite (pytest)
├── evals/              # 30-example benchmark dataset (dataset_v1.jsonl) & 4-way ablation runner
├── scripts/            # Live API smoke test script (smoke_test.py)
├── web/                # Next.js TypeScript UI workbench (http://localhost:3000)
│   ├── src/            # App Router, /api/[...path] SSE proxy, and TriageWorkbench UI
│   └── .env.local.example
├── Dockerfile          # Multi-layer non-root python:3.12-slim container image
├── docker-compose.yml  # Local PostgreSQL 16 + API stack
├── pyproject.toml      # Project metadata, pytest, and ruff configuration
├── requirements.txt    # Pinned runtime dependencies
├── prd.md              # Product Requirements Document
├── .gitignore          # Excludes .env, .venv, web/node_modules, web/.next, caches
├── .dockerignore       # Excludes secrets, tests, evals, web/, and build artifacts
└── .env.example        # Environment variable template
```

---

## Quickstart (Local Development)

### Prerequisites
- Python `3.12+`
- Node.js `20+` and `npm` (for the Next.js UI in `web/`)
- PostgreSQL `16+` or Docker Desktop (offline tests use in-memory SQLite)
- Google Gemini API key (`GEMINI_API_KEY`)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

*(On Linux/macOS: `source .venv/bin/activate && pip install -e ".[dev]"`)*

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your secrets:

```powershell
Copy-Item .env.example .env
```

Key variables in `.env` (see [`.env.example`](.env.example) for the complete list):
- **Core & Secrets:** `APP_ENV` (`development` | `staging` | `production`, where `production` disables `/docs`, `/redoc`, `/openapi.json`), `LOG_LEVEL`, `CORS_ORIGINS`, `GEMINI_API_KEY`, `DATABASE_URL` (`postgres://` and `postgresql://` auto-normalize to `postgresql+asyncpg://`).
- **Models & Thinking:** `TIER1_MODEL`, `TIER2_MODEL`, `STREAM_MODEL`, `TIER1_THINKING_BUDGET` (`0`), `TIER2_THINKING_BUDGET` (`512`), `STREAM_THINKING_BUDGET` (`0`), `LLM_EXTRACT_TEMPERATURE`, `LLM_STREAM_TEMPERATURE`, `PROMPT_VERSION`. *(Note: newer Gemini API keys use `gemini-3.5-flash-lite` for Tier 1/Stream and `gemini-2.5-pro` or `gemini-3.1-pro-preview` for Tier 2.)*
- **Admission & Retries:** `TPM_BUDGET` (`250000`), `INITIAL_CONCURRENCY` (`6`), `MIN_CONCURRENCY` (`2`), `MAX_CONCURRENCY` (`16`), `ADMISSION_WAIT_TIMEOUT_S` (`5.0`), `AIMD_SUCCESS_THRESHOLD` (`10`), `LLM_MAX_RETRIES` (`2`).
- **Domain & Costing:** `HIGH_VALUE_ESCALATION_INR` (`5000.0`), `USD_TO_INR` (`85.0`), `TIER1_*_USD_PER_1M`, `TIER2_*_USD_PER_1M`.

### 3. Run the API Server

```powershell
uvicorn upi_triage.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive Swagger UI is available at `http://localhost:8000/docs` when `APP_ENV != production`.

### 4. Run the Next.js Web UI (`web/`)

With the FastAPI backend running on `http://localhost:8000` (via `docker compose up --build` or `uvicorn`), start the Next.js frontend:

```powershell
cd c:\Agent\web
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. All UI requests route through the Next.js proxy (`/api/[...path]`) on `http://localhost:3000` to `BACKEND_API_URL` (default: `http://localhost:8000`). Set `BACKEND_API_URL` / `NEXT_PUBLIC_APP_URL` in `web/.env.local` (from [`web/.env.local.example`](web/.env.local.example)) if running on custom ports, and configure `CORS_ORIGINS` in `.env` if needed.

**UI Capabilities:**
- **Triage & SSE Stream tab:** One-click sample dispute presets (High-Value Debit, Hinglish SMS, Missing UTR, Fraud + Prompt Injection), structured ticket extraction, verbatim `evidence_quote` highlight, per-request telemetry pills, and live SSE reply streaming with **Stop Stream** abort cancellation.
- **Baseline vs Enhanced Improvements tab:** Live side-by-side **Compare Baseline vs Enhanced**, **Run 4-Scenario Live Ablation**, and **Run 10x Singleflight Burst Test** (plus live PostgreSQL metrics bar).

---

## Docker & Docker Compose

Run both PostgreSQL 16 and the containerized service (as non-root `appuser` on `python:3.12-slim`):

```bash
# Ensure .env exists with GEMINI_API_KEY set
docker compose up --build
```

Build the standalone container image:

```bash
docker build -t upi-dispute-triage:latest .
docker run --rm -p 8000:8000 --env-file .env upi-dispute-triage:latest
```

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Non-blocking liveness probe (`{"status": "ok", "env": "..."}`) |
| `GET /ready` | PostgreSQL readiness probe (`SELECT 1` with 2s timeout; `200` or `503`) |
| `GET /v1/metrics/summary` | Live SQL telemetry (`total_extractions`, `coalesced_requests`, rates, `p50/p95` ms, INR cost) |
| `POST /v1/triage/extract` | Extract & persist validated `DisputeTriageResult` (supports `Idempotency-Key` header) |
| `POST /v1/triage/stream` | Stream customer response draft via SSE (`metadata`, `delta`, `: keep-alive`, `done`, `error`) |

### Example Request: `POST /v1/triage/extract`

```bash
curl -X POST http://localhost:8000/v1/triage/extract \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: demo-req-001" \
  -d '{
    "text": "Paid Rs 6200 via PhonePe to flipkart@axisbank for order FK-77412. Amount debited from HDFC account but order failed. UTR 419988776655.",
    "customer_tier": "standard"
  }'
```

**Response Telemetry Headers (`POST /v1/triage/extract`):**
`X-Initial-Model`, `X-Final-Model`, `X-Escalated`, `X-Repair-Attempts`, `X-Grounding-Passed`, `X-Coalesced-Waiters`, `X-Idempotency-Hit`, `X-Input-Tokens`, `X-Cached-Tokens`, `X-Output-Tokens`, `X-Cost-Inr`, `X-Latency-Ms`, `X-Request-ID`.

### Error Mapping

All domain errors (`TriageServiceError`) return a uniform JSON envelope with `X-Request-ID`:

```json
{
  "error_code": "MODEL_RATE_LIMITED",
  "message": "Upstream inference capacity is temporarily saturated. Retry after backoff.",
  "request_id": "9f3c2a1b-...",
  "retry_after_s": 2
}
```

- `422`: Pydantic input validation error (e.g., unknown fields or text `< 10` chars)
- `429`: AIMD / TPM backpressure queue timeout (`ADMISSION_WAIT_TIMEOUT_S`, default `5.0s`)
- `502`: Permanent upstream provider error (`400`/`401`/`403`/`404`) or unrecoverable invalid/ungrounded output
- `503`: Transient upstream overload after bounded retries
- `504`: Upstream read/connect timeout after bounded retries

---

## Testing, Linting & Evaluation

### Run Offline Tests & Linter

The unit and FastAPI integration test suite runs completely offline using `FakeLLMClient` and in-memory SQLite (`aiosqlite`):

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests evals scripts
```

### Run Live Smoke Test

Against a running local or deployed instance:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_test.py --url http://127.0.0.1:8000
```

### Run 4-Way Ablation & Concurrency Benchmark

Evaluates [dataset_v1.jsonl](evals/dataset_v1.jsonl) (30 examples across normal English, Hinglish/high-value/prompt-injection edge cases, and ambiguous/null-UTR inputs) across Baseline, Self-Refine, Full Cascade, and a 20-request Singleflight burst, writing `evals/results/benchmark_report.json`:

```powershell
.\.venv\Scripts\python.exe evals/run_benchmark.py --url http://127.0.0.1:8000
```

---

## Performance Optimizations & Baseline vs. Enhanced Comparison

### Architectural Improvements Over a Normal Baseline Model

| Capability | Normal Baseline (Single-Shot Small Model) | Enhanced UPI Triage Engine |
| :--- | :--- | :--- |
| **Schema & Business Rule Recovery** | Fails (`HTTP 502`) on minor JSON/UTR/escalation slips | **1-Step Self-Refine Repair** (`src/upi_triage/llm/pipeline.py`) feeds `ValidationError.errors()` back once to recover on Tier 1 |
| **Hard / Mixed-Script Accuracy** | Limited to small model (`TIER1_MODEL`) | **FrugalGPT Cascade** keeps routine cases on Tier 1 and escalates only confidence-gate failures to `TIER2_MODEL` |
| **Citation Grounding** | No check for hallucinated quotes | **Deterministic Evidence Verifier** (`src/upi_triage/core/verifier.py`) checks normalized verbatim substring match in `< 1 ms` at ₹0 token cost |
| **Duplicate Burst Handling** | `N` concurrent identical requests trigger `N` paid LLM calls | **L1 Singleflight + L2 Postgres Idempotency** coalesces concurrent bursts to `1` call and serves repeat `Idempotency-Key` hits from Postgres |
| **Transient Outage & Quota Resilience** | Fails on first `503` or floods upstream under bursts | **Bounded Jittered Retries** (`max_retries=2`), **TPM Bucket + AIMD** (`min=2`, `initial=6`, `max=16`), and UI `Retry-After` auto-retry |
| **Thinking Token Control** | Unbounded server-default reasoning latency | **Model-Aware `ThinkingConfig`** disables/minimizes thinking on Tier 1 & SSE streaming (`0` / `MINIMAL`) while capping Tier 2 (`512` / `LOW`) |
| **Non-Blocking DB & Streaming** | Holding DB sessions or buffering proxies stall pools | DB sessions acquired strictly outside LLM waits; pure-ASGI middleware + `8s` non-cancelling SSE heartbeats + disconnect abort |

### Verified & Observed Results

#### 1. Automated Offline Test & Build Verification (Observed)
- **Backend Unit & ASGI Integration Suite (`pytest -v`):** **36 passed in 4.63s** (`ruff check src tests evals scripts` passed with 0 errors), covering:
  - **20-Request Concurrent Singleflight Stress (`test_benchmark_concurrency_stress_runner_against_asgi`):** `20/20` HTTP `200`, `1` upstream LLM call, `19` coalesced waiters (**95% upstream call & cost reduction**).
  - **Self-Refine Repair (`test_pipeline_self_refine_recovers_on_single_repair_turn`):** Recovered invalid Tier 1 escalation output in `1` repair call (`escalated: false`).
  - **FrugalGPT Escalation (`test_pipeline_frugalgpt_escalates_to_tier2_when_repair_or_finish_reason_fails`):** Escalated ungrounded Tier 1 output to Tier 2 (`escalated: true`, `grounding_passed: true`).
  - **AIMD Single-Throttle Guard (`test_pipeline_throttles_aimd_only_once_across_retries`):** `3` failed `503` attempts halved concurrency once (`6 → 3`), respecting `min_concurrency=2`.
  - **All HTTP Error & Stream Contracts:** Verified `200`, `422`, `429` (`Retry-After: 2`), `502`, `503`, `504`, `: keep-alive` SSE heartbeats, and slot release on client disconnect.
- **Next.js Frontend (`cd web && npm run lint && npm run build`):** TypeScript check (`tsc --noEmit`) and production build exited `0` (`/`, `/_not-found`, and `/api/[...path]`).

#### 2. Observed Live Docker + PostgreSQL + Gemini (`gemini-3.5-flash-lite`) Timings
Measured directly from `docker compose logs api` during live local runs:
- **`GET /ready` & `GET /v1/metrics/summary`:** `7.02 ms – 11.81 ms` and `8.53 ms – 27.20 ms` (`200 OK`).
- **L2 PostgreSQL Idempotency Hit (`POST /v1/triage/extract`):** **`30.19 ms – 57.02 ms`** (bypassed Gemini API completely; ₹0 incremental LLM cost).
- **Fresh Tier 1 Extraction (`POST /v1/triage/extract`):** **`2,490.12 ms`** end-to-end (`~2,282 ms` remote Gemini HTTPS call + **`~64 ms`** local validation and PostgreSQL write).
- **Transient `503` Recovery (`POST /v1/triage/extract`):** Gemini returned `503 Service Unavailable` after `2,640 ms` → `186 ms` jittered backoff → retry succeeded in `1,533 ms` + `21 ms` local processing (**`4,433.06 ms`** total, `HTTP 200` instead of failing).
- **SSE Customer Draft Stream (`POST /v1/triage/stream`):** **`1,745.91 ms – 3,110.64 ms`** (`200 OK`, `1,041–1,196` chars streamed, `322–331` input tokens, `220–258` output tokens).

*(Note: Full 30-example live Gemini ablation numbers in `evals/results/benchmark_report.json` are generated on demand by running `evals/run_benchmark.py --url http://127.0.0.1:8000`.)*

---

## Engineering Issues Encountered & Resolutions

| # | Issue Encountered | Root Cause | Resolution |
| :--- | :--- | :--- | :--- |
| 1 | **`HTTP 502`: `Schema properties.amount_inr.exclusiveMinimum Extra inputs are not permitted`** | Pydantic v2 `Field(gt=0)` emits JSON Schema Draft 2020-12 `exclusiveMinimum` and `extra="forbid"` emits `additionalProperties: false`, which `google.genai.types.Schema` (`extra="forbid"`) rejected before sending to Gemini. | Added `to_gemini_response_schema()` in [client.py](src/upi_triage/llm/client.py) to map `exclusiveMinimum`/`exclusiveMaximum` to `minimum`/`maximum` and strip `additionalProperties` for Gemini, while keeping strict local Pydantic validation. |
| 2 | **`HTTP 400 INVALID_ARGUMENT` on `gemini-3.5-flash-lite` streaming** | Gemini 2.5 uses `thinking_budget` (int), whereas Gemini 3+ / 3.5+ models (`gemini-3.5-flash-lite`) use `thinking_level` (`MINIMAL`/`LOW`/`MEDIUM`/`HIGH`) and reject `thinking_budget=0`. Also `gemini-2.5-flash-lite` returned `404` on newer API keys. | Updated `build_thinking_config()` in [client.py](src/upi_triage/llm/client.py) to send `thinking_budget` for `gemini-2.5-*`, map budgets to `thinking_level` (`MINIMAL`/`LOW`/`MEDIUM`/`HIGH`) for `gemini-3*`/`4*`, and omit `thinking_config` for unsupported models. |
| 3 | **Spurious `HTTP 429 MODEL_RATE_LIMITED` on localhost during Triage + Stream** | A single `503` request with 2 retries triggered `record_throttle()` 3× (`6 → 3 → 1`). With `concurrency_limit=1`, parallel `extract` + `stream` self-contended and the `1.5s` queue timeout expired before the `~2–3.5s` Gemini call completed. | Added a `throttled_once` guard per `_invoke_model()` call in [pipeline.py](src/upi_triage/llm/pipeline.py), added `MIN_CONCURRENCY=2` floor in [admission.py](src/upi_triage/core/admission.py), raised default `ADMISSION_WAIT_TIMEOUT_S` to `5.0s` in [config.py](src/upi_triage/core/config.py), and added `Retry-After` auto-retry in [api.ts](web/src/lib/api.ts). |
| 4 | **Hardcoded settings & `prompt_version` drift from `.env`** | `TriagePipelineResult` hardcoded `prompt_version` to `"v1.0"`, and admission defaults, temperatures, DB pool sizes, escalation threshold, and model pricing were duplicated outside `Settings`. | Centralized all values in [config.py](src/upi_triage/core/config.py) + [.env.example](.env.example), added `AdaptiveAdmissionController.from_settings()`, and added `test_env_example_loads_cleanly_and_covers_all_settings_fields` for 1:1 parity. |
| 5 | **Next.js port `8000` direct calls & stale `.next` `/_not-found` build invariant** | Browser originally called `localhost:8000` directly; adding `/api/[...path]` over an existing `.next` cache hit Next.js 15's `/_not-found` invariant error. | Added an unbuffered App Router proxy at [route.ts](web/src/app/api/[...path]/route.ts) routing all UI calls through `http://localhost:3000/api/...`, cleared `.next`, and verified a clean `next build`. |
| 6 | **SSE heartbeat cancellation & DB pool safety** | Calling `asyncio.wait_for(aiter.__anext__(), timeout=8.0)` cancels the underlying stream iterator on heartbeat timeout, and `BaseHTTPMiddleware` or holding an `AsyncSession` across LLM calls degrades streaming and DB pools. | Used pure ASGI `RequestContextMiddleware` ([logging.py](src/upi_triage/core/logging.py)), `asyncio.wait({next_task}, timeout=...)` without cancelling `__anext__()` ([stream.py](src/upi_triage/api/stream.py)), and short-lived `AsyncSession` scopes strictly outside LLM calls ([triage.py](src/upi_triage/api/triage.py)). |
