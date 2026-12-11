# Product Requirements Document (PRD): UPI Dispute Triage Engine

| Metadata | Details |
| :--- | :--- |
| **Project Name** | UPI Dispute Triage Engine (`upi-dispute-triage`) |
| **Phase & Scope** | Phase 1 Capstone — Production Model-Backed Backend Service |
| **Primary Stack** | Python 3.12+, FastAPI, Pydantic v2, `asyncio`, `httpx`, Official Async LLM SDK, PostgreSQL (`asyncpg` + SQLAlchemy 2.0 Async), Docker |
| **Target Environment** | Containerized deployment on managed cloud PaaS / Cloud Run + Managed PostgreSQL |

---

## 1. Problem Statement & Product Vision

### 1.1 Business Problem
Payment gateways, merchant aggregators, and fintech support desks receive thousands of noisy customer dispute messages daily—mixing English, Hinglish, bank SMS alerts, and partial transaction logs—regarding debited-but-uncredited UPI transfers, pending refunds, and duplicate charges. Manual triage creates three operational bottlenecks:
1. **High Triage Latency:** Agents spend minutes reading unstructured messages to extract 12-digit UTR numbers, INR amounts, and escalation severity.
2. **Duplicate Retries & Burst Traffic:** Flaky mobile networks cause apps and webhooks to retry identical `POST` requests concurrently, triggering duplicate LLM calls and upstream `429` rate limits.
3. **Accuracy vs. Cost Trade-Off:** Running a flagship model on every simple query inflates INR unit costs, while relying solely on a small model risks hallucinated UTR numbers or missed high-value escalations.

### 1.2 Product Vision
Build a **concurrent, resilient, self-verifying AI backend** that ingests unstructured UPI dispute text, returns strictly validated structured triage tickets (`POST /v1/triage/extract`), streams policy-compliant customer response drafts (`POST /v1/triage/stream`), persists idempotent audit records in PostgreSQL, and proves accuracy, latency, and INR cost efficiency through an automated evaluation benchmark.

---

## 2. System Architecture & Phase 1 Technical Stack

The backend enforces strict separation of concerns using a `src/` package layout, dependency injection (`Depends()`), typed configuration (`pydantic-settings`), and clean async resource lifecycles (`lifespan`):

```text
Client / Webhook
      │
      ├──► GET  /health, /ready, /v1/metrics/summary
      ├──► POST /v1/triage/stream  ──► SSE Stream (Heartbeats + Delta Chunks + Telemetry)
      └──► POST /v1/triage/extract
                 │
                 ▼
      [1. Pydantic Input Guardrails & SHA-256 Fingerprinting]
                 │
                 ▼
      [2. Two-Tier Deduplication: L1 Singleflight Future Map ──► L2 Postgres Idempotency]
                 │ (cache miss)
                 ▼
      [3. Token-Aware TPM Bucket + Adaptive Concurrency (AIMD) Gate]
                 │
                 ▼
      [4. FrugalGPT Cascade — Stage 1: Fast/Cheap Model (Locked Prompt Prefix)]
                 │
                 ▼
      [5. Deterministic Gate: Pydantic Schema + Cross-Field Rules + Evidence Quote Check]
                 ├──► Minor Math/Format Error ──► [1-Step Self-Refine Repair Loop]
                 └──► Still Invalid / Low Confidence ──► [FrugalGPT Escalation: Flagship Model]
                 │
                 ▼
      [6. Idempotent PostgreSQL Write (Validated JSONB + Token/Cost/Latency Telemetry)]
```

---

## 3. Core Functional Requirements (FR)

### FR-1: Structured Dispute Triage Endpoint (`POST /v1/triage/extract`)
* **Input Contract (`DisputeExtractRequest`):**
  * `text`: Required `str` (`min_length=10`, `max_length=15000`, whitespace-stripped).
  * `customer_tier`: Optional `Literal["standard", "merchant", "vip"] = "standard"`.
  * Optional HTTP Header `Idempotency-Key` (`max_length=128`).
  * Configured with `model_config = ConfigDict(extra="forbid")` so unknown keys fail immediately with `HTTP 422`.
* **Output Contract (`DisputeTriageResult`):**
  * `category`: `Literal["UPI_DEBIT_NOT_CREDITED", "REFUND_DELAY", "DUPLICATE_CHARGE", "MERCHANT_SETTLEMENT", "FRAUD_UNAUTHORIZED", "OTHER"]`.
  * `priority`: `Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]`.
  * `sentiment`: `Literal["CALM", "FRUSTRATED", "URGENT"]`.
  * `amount_inr`: `float | None` (`gt=0`, `le=10_000_000`).
  * `utr_number`: `str | None` (validated against 12-digit numeric pattern `^\d{12}$`).
  * `order_id`: `str | None`.
  * `merchant_vpa`: `str | None`.
  * `requires_human_escalation`: `bool`.
  * `evidence_quote`: `str | None` (verbatim span copied from the dispute text supporting the extracted amount/UTR/claim).
  * `summary`: `str` (`max_length=240`).
* **Deterministic Business Validators (`@model_validator`):**
  1. **Mandatory Escalation Rule:** If `category == "FRAUD_UNAUTHORIZED"` OR (`category == "UPI_DEBIT_NOT_CREDITED"` and `amount_inr is not None and amount_inr >= 5000`), `requires_human_escalation` must be `True`.
  2. **Grounding Verifier:** If `evidence_quote` is non-null, its normalized text must appear as a substring inside the normalized input `text` (preventing fabricated citations).

### FR-2: Streaming Customer Response Draft Endpoint (`POST /v1/triage/stream`)
* Accepts `DisputeStreamRequest` (`text`, `customer_name: str | None = None`, `tone: Literal["empathetic", "formal"] = "empathetic"`).
* Returns `StreamingResponse(media_type="text/event-stream")` with `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no`.
* Emits JSON-encoded SSE frames:
  * `event: metadata` (initial `request_id` and `model` selected).
  * `event: delta` (`{"text": "..."}` per generated chunk).
  * `: keep-alive\n\n` SSE comment heartbeat if upstream generation pauses > 8 seconds.
  * `event: error` (if an upstream failure occurs after HTTP `200` headers are flushed).
  * `event: done` (`{"finish_reason": "...", "total_chars": ...}`).
* Checks `await request.is_disconnected()` on each chunk to abort upstream generation immediately when a client drops, and logs token usage in `finally:`.

### FR-3: Operations & Observability Endpoints
* `GET /health`: Non-blocking liveness probe returning `{"status": "ok", "env": "<APP_ENV>"}` in `<10 ms` with zero external calls.
* `GET /ready`: Readiness probe running `SELECT 1` against PostgreSQL with a 2-second timeout (`200 OK` or `503 Service Unavailable`).
* `GET /v1/metrics/summary`: Queries PostgreSQL to return live operational metrics (`total_extractions`, `coalesced_requests`, `escalation_rate_pct`, `repair_recovery_rate_pct`, `prefix_cache_hit_pct`, `p50_latency_ms`, `p95_latency_ms`, `total_cost_inr`).

### FR-4: Unified Error Handling Contract
* Domain exception hierarchy inheriting from `TriageServiceError` (`TransientProviderError`, `PermanentProviderError`, `InvalidModelOutputError`, `BackpressureLimitError`), chained via `raise ... from exc`.
* Global `@app.exception_handler(TriageServiceError)` returning uniform JSON:
  ```json
  {
    "error_code": "MODEL_RATE_LIMITED",
    "message": "Upstream inference capacity is temporarily saturated. Retry after backoff.",
    "request_id": "9f3c2a1b-...",
    "retry_after_s": 2
  }
  ```
* HTTP status mapping: `422` (Pydantic input invalid), `429` (AIMD backpressure queue full), `502` (permanent provider auth/request error or unrecoverable invalid model output), `503` (transient provider overload after bounded retries), `504` (upstream read/connect timeout).
* Strict cancellation safety: `asyncio.CancelledError` is logged and immediately re-raised without retrying.

---

## 4. Differentiating Systems & AI Architecture Requirements

### 4.1 In-Flight Request Coalescing ("Singleflight" Pattern)
* Maintain an in-memory `inflight_requests: dict[str, asyncio.Future[DisputeTriageResult]]` on `app.state` keyed by `sha256(f"{prompt_version}:{normalized_text}")`.
* When multiple identical requests arrive concurrently before the first finishes, follower coroutines increment `coalesced_waiters` and `await asyncio.shield(future)` rather than issuing duplicate LLM calls.
* If the leader fails with a transient error, the exception propagates to waiters and the key is removed in `finally:` so subsequent retries execute cleanly.

### 4.2 Token-Aware Backpressure + Adaptive Concurrency (AIMD)
* Estimate input tokens locally (`len(text) // 3`) before dispatching to the model API.
* Gate outbound calls through an `AdaptiveAdmissionController` combining:
  * **Token-Bucket TPM Limiter:** Debits estimated tokens against a configured per-minute token budget.
  * **AIMD Concurrency Window:** Starts at `concurrency_limit = 6`. Increases by `+1` (up to `max_concurrency = 16`) after every 10 consecutive error-free responses; halves immediately (`max(1, limit // 2)`) upon any upstream `429` or `503`.
  * **Early Load Shedding:** If a request waits longer than `1.5s` for admission capacity, fail fast with `HTTP 429` + `Retry-After` rather than letting sockets queue until timeout.

### 4.3 Deterministic Validation-Guided Repair Loop (*Self-Refine*, Madaan et al., 2023)
* When the model returns `HTTP 200` with valid JSON that violates Pydantic field constraints, `@model_validator` business rules (e.g., high-value UPI debit missing `requires_human_escalation=True`), or the `evidence_quote` substring check:
  * Execute **at most 1 bounded repair turn** sending the invalid JSON payload alongside the exact deterministic `ValidationError` messages (`exc.errors()`) so the model corrects the specific discrepancy.

### 4.4 Confidence-Gated Model Cascading (*FrugalGPT*, Chen et al., 2023)
* **Tier 1 (Default):** Dispatch every request to the fast, low-cost model (e.g., `gemini-2.5-flash-lite` or `gemini-3.8-flash`).
* **Deterministic Gate:** Verify (a) schema + business rules pass (after at most 1 repair attempt), (b) `finish_reason == "STOP"`, and (c) `evidence_quote` grounding check passes.
* **Tier 2 (Escalation):** If the gate fails, automatically escalate the request to the flagship model (`gemini-2.5-pro`), set `escalated = True`, and log both `initial_model` and `final_model`.

### 4.5 Prefix-Cache-Friendly Prompt Layout + Cache Telemetry
* Lock static instructions, NPCI/UPI triage rules, and 4 curated few-shot examples (including Hinglish and missing-UTR cases) at the top of `system_instruction`—never interpolating timestamps, request IDs, or user data into the prefix.
* Sanitize XML delimiters (`</dispute_text>`) in untrusted user input and pass it strictly in the `user` turn.
* Capture `input_tokens`, `cached_tokens`, and `output_tokens` from response `usage_metadata` to compute exact INR cost and prefix cache hit rate.

### 4.6 PostgreSQL as Built-In Idempotency & Observability Store
* Acquire a pooled `AsyncSession` **only after** LLM inference completes (never holding a DB connection open across multi-second network waits).
* Persist results into `triage_extractions` using `INSERT ... ON CONFLICT (idempotency_key) DO NOTHING`:

| Column | Type | Purpose |
| :--- | :--- | :--- |
| `id` | `UUID PRIMARY KEY` | Unique extraction record ID |
| `idempotency_key` | `VARCHAR(128) UNIQUE NOT NULL` | Client header or SHA-256 `(content_hash, prompt_version)` |
| `content_hash` | `CHAR(64) NOT NULL` | Normalized dispute fingerprint |
| `prompt_version` | `VARCHAR(32) NOT NULL` | Tracks prompt/schema revisions (`v1.0`) |
| `initial_model` / `final_model` | `VARCHAR(64) NOT NULL` | Tracks FrugalGPT routing path |
| `escalated` | `BOOLEAN NOT NULL` | Whether Tier 2 escalation was triggered |
| `repair_attempts` | `SMALLINT NOT NULL` | `0` or `1` Self-Refine repair pass |
| `grounding_passed` | `BOOLEAN NOT NULL` | Result of verbatim `evidence_quote` verifier |
| `coalesced_waiters` | `INTEGER NOT NULL` | Count of concurrent requests deduplicated in flight |
| `input_tokens` / `cached_tokens` / `output_tokens` | `INTEGER NOT NULL` | Exact provider token accounting |
| `cost_inr` | `NUMERIC(10, 6) NOT NULL` | Computed INR API spend per request |
| `latency_ms` | `INTEGER NOT NULL` | End-to-end processing time |
| `extracted_data` | `JSONB NOT NULL` | Validated `DisputeTriageResult` payload |
| `created_at` | `TIMESTAMPTZ NOT NULL` | UTC creation timestamp |

---

## 5. Non-Functional Requirements (NFR)

* **Latency SLAs:**
  * `GET /health`: `< 10 ms` under concurrent load.
  * `POST /v1/triage/extract` (Tier 1 hit): `p50 < 1,500 ms`, `p95 < 3,000 ms`.
  * `POST /v1/triage/extract` (Escalated Tier 2): `p95 < 5,500 ms`.
  * `POST /v1/triage/stream`: Time to First Token (`TTFT`) `< 600 ms`.
* **Timeout & Retry Budgets:**
  * Explicit `httpx.Timeout(connect=5.0, read=20.0, write=5.0, pool=5.0)` injected into the async model client with SDK internal retries disabled (`attempts=1`).
  * Bounded exponential backoff with full jitter (`max_retries=2`, `base_delay=0.5s`, `max_delay=4.0s`) applied **only** to transient codes (`408`, `429`, `500`, `502`, `503`, `504`) and timeouts—never to `400`, `401`, `403`, or `404`.
* **Security & Configuration:**
  * All secrets (`GEMINI_API_KEY`, `DATABASE_URL`) typed as `SecretStr` in `pydantic-settings`; `.env` excluded via `.gitignore` and `.dockerignore`.
  * Raw user dispute text is never logged at `INFO` or `ERROR` levels in production (`APP_ENV=production` emits single-line JSON logs to `stdout` and disables `/docs`).
  * Container runs as non-root `appuser` on `python:3.12-slim`.

---

## 6. Work Breakdown Structure (Tasks, Subtasks & Goals)

### Milestone 1: Project Scaffolding, Configuration & Observability Foundation
* **Task 1.1 — Initialize `src/` Package & Dependency Lockfile**
  * **Subtasks:** Create `src/upi_triage/` module hierarchy (`api/`, `core/`, `db/`, `llm/`, `prompts/`, `schemas/`), configure `pyproject.toml`, generate pinned `requirements.txt`, and set up `.gitignore` + `.env.example`.
  * **Goal:** Guarantee deterministic, reproducible installs across local `.venv`, CI, and Docker builds.
* **Task 1.2 — Typed Settings & Environment Separation (`core/config.py`)**
  * **Subtasks:** Implement `Settings(BaseSettings)` with `SecretStr` for keys, automatic normalization of `postgres://` / `postgresql://` into `postgresql+asyncpg://`, and environment flags (`APP_ENV`, `LOG_LEVEL`, model names, timeouts).
  * **Goal:** Fail fast on missing secrets at startup and separate dev vs. prod behavior without code edits.
* **Task 1.3 — Structured JSON Logging & Health Probes (`core/logging.py`, `api/ops.py`)**
  * **Subtasks:** Implement `JsonFormatter` writing to `sys.stdout`, attach request-ID correlation middleware, and build `GET /health` and `GET /ready`.
  * **Goal:** Enable zero-overhead liveness monitoring and searchable production logs.

### Milestone 2: Domain Schemas, Prompt Engineering & Deterministic Verifiers
* **Task 2.1 — Pydantic Request/Response Contracts & Business Validators (`schemas/triage.py`)**
  * **Subtasks:** Define `DisputeExtractRequest` (`extra="forbid"`), `DisputeTriageResult` with `Literal` enums, 12-digit UTR regex validator, and `@model_validator` enforcing high-value escalation rules.
  * **Goal:** Enforce strict data contracts at both the HTTP boundary and the LLM output boundary.
* **Task 2.2 — Deterministic Evidence Grounding Verifier (`core/verifier.py`)**
  * **Subtasks:** Write a pure Python function normalizing whitespace/punctuation and verifying that every non-null `evidence_quote` exists verbatim in the input dispute text.
  * **Goal:** Detect fabricated transaction details deterministically in `< 1 ms` at ₹0 token cost.
* **Task 2.3 — Prefix-Cache-Optimized Prompt Module (`prompts/triage_v1.py`)**
  * **Subtasks:** Author static `SYSTEM_INSTRUCTION` containing UPI triage rules and 4 few-shot examples (normal, Hinglish, missing UTR, prompt-injection defense), plus `build_user_prompt()` with XML tag sanitization (`</dispute_text>`).
  * **Goal:** Maximize provider prefix cache hit rates while isolating untrusted user text from system instructions.

### Milestone 3: Async Model Client, Reliability & Research Pipelines
* **Task 3.1 — Async Provider Adapter & Bounded Retry Engine (`llm/client.py`, `llm/retry.py`)**
  * **Subtasks:** Configure `httpx.AsyncClient` with granular timeouts, disable SDK auto-retries, classify `APIError` codes into `TransientProviderError` vs. `PermanentProviderError`, and implement jittered exponential backoff with `asyncio.CancelledError` pass-through.
  * **Goal:** Prevent worker stalls, retry storms, and wasted calls on non-retryable errors.
* **Task 3.2 — Self-Refine Validation-Guided Repair Loop (`llm/pipeline.py`)**
  * **Subtasks:** Catch Pydantic `ValidationError` and grounding failures on Tier 1 output and run at most 1 repair call passing the invalid JSON + structured `exc.errors()` diagnostics.
  * **Goal:** Recover from minor math/formatting errors without escalating immediately to the expensive model.
* **Task 3.3 — FrugalGPT Confidence-Gated Cascade (`llm/pipeline.py`)**
  * **Subtasks:** Evaluate post-repair output against the deterministic confidence gate (`schema_valid and grounding_passed and finish_reason == "STOP"`), escalating failures to Tier 2 (`gemini-2.5-pro`) and recording telemetry flags.
  * **Goal:** Achieve flagship-level extraction accuracy while keeping routine disputes on the low-cost tier.

### Milestone 4: Concurrency Controls & SSE Streaming Endpoint
* **Task 4.1 — In-Flight Singleflight Coalescer (`core/coalescer.py`)**
  * **Subtasks:** Implement `SingleflightCoalescer` using `dict[str, asyncio.Future]` and `asyncio.shield()` keyed by SHA-256 content hash, tracking `coalesced_waiters`.
  * **Goal:** Deduplicate simultaneous burst retries into a single upstream LLM API call.
* **Task 4.2 — Token-Aware TPM Bucket + AIMD Concurrency Gate (`core/admission.py`)**
  * **Subtasks:** Implement async context manager `admission_gate.acquire(est_tokens)` combining a token-per-minute bucket, dynamic AIMD concurrency adjustment (`+1` on 10 successes, `/2` on `429`/`503`), and `1.5s` queue timeout shedding `HTTP 429`.
  * **Goal:** Protect the service from TPM throttling and cascading latency under variable-length document bursts.
* **Task 4.3 — SSE Customer Draft Streaming Endpoint (`api/stream.py`)**
  * **Subtasks:** Build `POST /v1/triage/stream` using `StreamingResponse`, JSON-encoded `delta`/`done`/`error` frames, 8-second keep-alive heartbeats, `request.is_disconnected()` cancellation, and post-stream telemetry persistence.
  * **Goal:** Deliver `< 600 ms` Time to First Token without proxy buffering or leaked upstream streams on client disconnect.

### Milestone 5: Async PostgreSQL Persistence & SQL Analytics
* **Task 5.1 — Async Engine, ORM Model & Lifespan Management (`db/session.py`, `db/models.py`)**
  * **Subtasks:** Configure `create_async_engine` (`pool_size=5, max_overflow=5, pool_pre_ping=True`), define `TriageExtractionORM` matching the schema in Section 4.6, and initialize/dispose cleanly in FastAPI `lifespan`.
  * **Goal:** Ensure non-blocking database I/O without holding DB connections open during LLM API calls.
* **Task 5.2 — Idempotent Repository & SQL Metrics Query (`db/repository.py`)**
  * **Subtasks:** Implement `save_extraction_idempotent()` using `INSERT ... ON CONFLICT (idempotency_key) DO NOTHING` and `get_metrics_summary()` computing `PERCENTILE_CONT(0.50/0.95)`, escalation %, repair %, cache hit %, and INR cost in SQL.
  * **Goal:** Guarantee safe client retries and zero-infra observability directly inside PostgreSQL.

### Milestone 6: Automated Testing, Containerization & Cloud Deployment
* **Task 6.1 — Unit & Integration Test Suites (`tests/`)**
  * **Subtasks:** Write `pytest` unit tests (verifiers, backoff math, AIMD window, Singleflight coalescing, prompt escaping) and async FastAPI integration tests (`httpx.AsyncClient` + `ASGITransport` + `app.dependency_overrides`) covering `200`, `422`, `429`, `502`, `503`, `504`, and SSE streaming.
  * **Goal:** Verify deterministic plumbing, error mapping, and concurrency controls offline in `< 3 seconds`.
* **Task 6.2 — Multi-Layer `Dockerfile` & Local Container Verification**
  * **Subtasks:** Create `.dockerignore` and `Dockerfile` (installing `requirements.txt` before `src/`, non-root `appuser`, `exec uvicorn ... --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers`), build image, and verify locally.
  * **Goal:** Produce a secure, fast-rebuilding, portable container artifact.
* **Task 6.3 — Cloud Deployment & Public Smoke Test (`scripts/smoke_test.py`)**
  * **Subtasks:** Provision managed PostgreSQL + Web Service (Render / Railway / Cloud Run), inject production secrets, configure `/health` probe, and execute automated smoke tests against the live `https://` endpoint.
  * **Goal:** Ship a verified public API with persistent cloud storage and structured JSON logs.

### Milestone 7: Quantitative Evaluation & Ablation Benchmark
* **Task 7.1 — Curate 30-Example UPI Dispute Dataset (`evals/dataset_v1.jsonl`)**
  * **Subtasks:** Author 30 realistic examples split across normal English disputes (15), messy Hinglish/SMS dumps & high-value escalation edge cases (10), and ambiguous/non-UTR inputs expecting `null` (5).
  * **Goal:** Establish an uncontaminated, representative ground-truth benchmark.
* **Task 7.2 — Run 4-Way Ablation & Concurrency Benchmarks (`evals/run_benchmark.py`)**
  * **Subtasks:** Execute evaluation runner against the deployed public URL comparing:
    1. *Baseline:* Small model only (no repair, no cascade).
    2. *Variant B:* Small model + Self-Refine repair loop.
    3. *Variant C:* Full pipeline (Small + Repair + FrugalGPT cascade + Grounding verifier).
    4. *Stress Test:* 20 concurrent identical requests verifying Singleflight (`coalesced_waiters = 19`) and prefix cache warmup.
  * **Goal:** Commit `evals/results/benchmark_report.json` proving field accuracy, null-hallucination rate, p50/p95 latency, and INR cost per 1,000 disputes.

---

## 7. Definition of Done (Phase 1 Exit Criteria)

1. Public HTTPS endpoint responds `200 OK` on `GET /health` and `GET /ready`.
2. `POST /v1/triage/extract` enforces Pydantic validation, Singleflight coalescing, AIMD backpressure, 1-step Self-Refine repair, FrugalGPT cascading, and idempotent PostgreSQL persistence.
3. `POST /v1/triage/stream` delivers incremental SSE deltas with heartbeats and clean disconnect cancellation.
4. `pytest` passes 100% of unit and integration tests offline.
5. `evals/results/benchmark_report.json` is committed with documented p50/p95 latency, field-level accuracy, cache hit rate, and INR cost comparisons across baseline vs. cascade pipelines.