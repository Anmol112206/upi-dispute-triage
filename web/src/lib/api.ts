export type CustomerTier = "standard" | "merchant" | "vip";
export type ResponseTone = "empathetic" | "formal";

export interface DisputeTriageResult {
  category:
    | "UPI_DEBIT_NOT_CREDITED"
    | "REFUND_DELAY"
    | "DUPLICATE_CHARGE"
    | "MERCHANT_SETTLEMENT"
    | "FRAUD_UNAUTHORIZED"
    | "OTHER";
  priority: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  sentiment: "CALM" | "FRUSTRATED" | "URGENT";
  amount_inr: number | null;
  utr_number: string | null;
  order_id: string | null;
  merchant_vpa: string | null;
  requires_human_escalation: boolean;
  evidence_quote: string | null;
  summary: string;
}

export interface TriageTelemetry {
  initialModel: string;
  finalModel: string;
  escalated: boolean;
  repairAttempts: number;
  groundingPassed: boolean;
  coalescedWaiters: number;
  idempotencyHit: boolean;
  inputTokens: number;
  cachedTokens: number;
  outputTokens: number;
  costInr: number;
  latencyMs: number;
  requestId: string;
}

export interface ExtractResponse {
  result: DisputeTriageResult;
  telemetry: TriageTelemetry;
}

export interface MetricsSummaryResponse {
  total_extractions: number;
  coalesced_requests: number;
  escalation_rate_pct: number;
  repair_recovery_rate_pct: number;
  prefix_cache_hit_pct: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_cost_inr: number;
  total_input_tokens: number;
  total_cached_tokens: number;
  total_output_tokens: number;
}

export interface ApiErrorDetail {
  status: number;
  error_code: string;
  message: string;
  request_id?: string;
  retry_after_s?: number;
}

export interface ComparisonRunOutcome {
  ok: boolean;
  data?: ExtractResponse;
  error?: ApiErrorDetail;
  clientWallMs: number;
}

export interface BurstTestResult {
  totalRequests: number;
  successCount: number;
  upstreamCalls: number;
  coalescedWaiters: number;
  savingsPct: number;
  singleCostInr: number;
  naiveCostInr: number;
  wallMs: number;
}

export const DISPLAY_APP_URL = (
  process.env.NEXT_PUBLIC_APP_URL || "http://localhost:3000"
).replace(/\/$/, "");

export const API_BASE_URL = "/api";

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException("Aborted", "AbortError"));
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function fetchWith429Retry(
  url: string,
  init: RequestInit,
  maxRetries = 1
): Promise<Response> {
  let attempt = 0;
  while (true) {
    const res = await fetch(url, init);
    if (res.status !== 429 || attempt >= maxRetries) {
      return res;
    }
    const headerRetry = Number(res.headers.get("Retry-After") || "2");
    const delayS = Number.isFinite(headerRetry)
      ? Math.min(10, Math.max(0.5, headerRetry))
      : 2;
    // Add slight jitter (0..300ms) so concurrent clients don't retry in lockstep
    const delayMs = delayS * 1000 + Math.floor(Math.random() * 300);
    attempt += 1;
    await sleepAbortable(delayMs, init.signal ?? undefined);
  }
}

async function parseErrorResponse(res: Response): Promise<ApiErrorDetail> {
  try {
    const data = await res.json();
    if (data && typeof data.error_code === "string") {
      return {
        status: res.status,
        error_code: data.error_code,
        message: data.message || res.statusText,
        request_id: data.request_id,
        retry_after_s: data.retry_after_s,
      };
    }
    if (Array.isArray(data?.detail)) {
      const msgs = data.detail
        .map((d: { loc?: unknown[]; msg?: string }) => {
          const loc = Array.isArray(d.loc) ? d.loc.join(".") : "input";
          return `${loc}: ${d.msg || "invalid"}`;
        })
        .join("; ");
      return {
        status: res.status,
        error_code: "VALIDATION_ERROR",
        message: msgs || "Invalid request input.",
      };
    }
    return {
      status: res.status,
      error_code: `HTTP_${res.status}`,
      message: typeof data?.detail === "string" ? data.detail : res.statusText,
    };
  } catch {
    return {
      status: res.status,
      error_code: `HTTP_${res.status}`,
      message: res.statusText || "Request failed",
    };
  }
}

export async function checkBackendStatus(): Promise<{
  healthOk: boolean;
  readyOk: boolean;
  env?: string;
}> {
  try {
    const [hRes, rRes] = await Promise.all([
      fetch(`${API_BASE_URL}/health`, { cache: "no-store" }),
      fetch(`${API_BASE_URL}/ready`, { cache: "no-store" }),
    ]);
    const hJson = hRes.ok ? await hRes.json() : null;
    return {
      healthOk: hRes.ok,
      readyOk: rRes.ok,
      env: hJson?.env,
    };
  } catch {
    return { healthOk: false, readyOk: false };
  }
}

export async function fetchMetricsSummary(): Promise<MetricsSummaryResponse> {
  const res = await fetch(`${API_BASE_URL}/v1/metrics/summary`, {
    cache: "no-store",
  });
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return res.json();
}

export async function extractDispute(params: {
  text: string;
  customer_tier: CustomerTier;
  idempotencyKey?: string;
  enableRepair?: boolean;
  enableCascade?: boolean;
}): Promise<ExtractResponse> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (params.idempotencyKey && params.idempotencyKey.trim()) {
    headers["Idempotency-Key"] = params.idempotencyKey.trim();
  }

  const query = new URLSearchParams();
  if (params.enableRepair !== undefined) {
    query.set("enable_repair", String(params.enableRepair));
  }
  if (params.enableCascade !== undefined) {
    query.set("enable_cascade", String(params.enableCascade));
  }
  const qs = query.toString();
  const url = `${API_BASE_URL}/v1/triage/extract${qs ? `?${qs}` : ""}`;

  const res = await fetchWith429Retry(
    url,
    {
      method: "POST",
      headers,
      body: JSON.stringify({
        text: params.text,
        customer_tier: params.customer_tier,
      }),
    },
    2
  );

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  const result: DisputeTriageResult = await res.json();
  const telemetry: TriageTelemetry = {
    initialModel: res.headers.get("X-Initial-Model") || "-",
    finalModel: res.headers.get("X-Final-Model") || "-",
    escalated: res.headers.get("X-Escalated") === "true",
    repairAttempts: Number(res.headers.get("X-Repair-Attempts") || "0"),
    groundingPassed: res.headers.get("X-Grounding-Passed") !== "false",
    coalescedWaiters: Number(res.headers.get("X-Coalesced-Waiters") || "0"),
    idempotencyHit: res.headers.get("X-Idempotency-Hit") === "true",
    inputTokens: Number(res.headers.get("X-Input-Tokens") || "0"),
    cachedTokens: Number(res.headers.get("X-Cached-Tokens") || "0"),
    outputTokens: Number(res.headers.get("X-Output-Tokens") || "0"),
    costInr: Number(res.headers.get("X-Cost-Inr") || "0"),
    latencyMs: Number(res.headers.get("X-Latency-Ms") || "0"),
    requestId: res.headers.get("X-Request-ID") || "-",
  };

  return { result, telemetry };
}

export async function compareBaselineVsEnhanced(params: {
  text: string;
  customer_tier: CustomerTier;
}): Promise<{ baseline: ComparisonRunOutcome; enhanced: ComparisonRunOutcome }> {
  const tag = `cmp-${Date.now()}`;

  const runOne = async (
    enableRepair: boolean,
    enableCascade: boolean,
    idemKey: string
  ): Promise<ComparisonRunOutcome> => {
    const t0 = performance.now();
    try {
      const data = await extractDispute({
        text: params.text,
        customer_tier: params.customer_tier,
        idempotencyKey: idemKey,
        enableRepair,
        enableCascade,
      });
      return {
        ok: true,
        data,
        clientWallMs: Math.round(performance.now() - t0),
      };
    } catch (err) {
      return {
        ok: false,
        error: err as ApiErrorDetail,
        clientWallMs: Math.round(performance.now() - t0),
      };
    }
  };

  const [baseline, enhanced] = await Promise.all([
    runOne(false, false, `${tag}-baseline`),
    runOne(true, true, `${tag}-enhanced`),
  ]);

  return { baseline, enhanced };
}

export async function runConcurrentBurstTest(params: {
  text: string;
  customer_tier: CustomerTier;
  concurrency?: number;
}): Promise<BurstTestResult> {
  const n = params.concurrency ?? 10;
  const tag = `burst-${Date.now()}`;
  const uniqueText = `${params.text} [burst-ref:${tag}]`;

  const t0 = performance.now();
  const outcomes = await Promise.allSettled(
    Array.from({ length: n }, (_, idx) =>
      extractDispute({
        text: uniqueText,
        customer_tier: params.customer_tier,
        idempotencyKey: `${tag}-${idx}`,
      })
    )
  );
  const wallMs = Math.round(performance.now() - t0);

  const successes = outcomes
    .filter((o): o is PromiseFulfilledResult<ExtractResponse> => o.status === "fulfilled")
    .map((o) => o.value);

  const maxWaiters = successes.reduce(
    (acc, item) => Math.max(acc, item.telemetry.coalescedWaiters),
    0
  );
  const singleCostInr = successes[0]?.telemetry.costInr ?? 0;
  const upstreamCalls = Math.max(1, successes.length - maxWaiters);
  const savingsPct =
    successes.length > 0
      ? Math.round(((successes.length - upstreamCalls) / successes.length) * 100)
      : 0;

  return {
    totalRequests: n,
    successCount: successes.length,
    upstreamCalls: successes.length > 0 ? upstreamCalls : 0,
    coalescedWaiters: maxWaiters,
    savingsPct,
    singleCostInr,
    naiveCostInr: singleCostInr * successes.length,
    wallMs,
  };
}

export interface StreamHandlers {
  onMetadata?: (meta: { request_id: string; model: string }) => void;
  onDelta?: (text: string) => void;
  onDone?: (done: { finish_reason: string; total_chars: number }) => void;
  onError?: (err: ApiErrorDetail) => void;
}

export async function streamDisputeReply(
  params: {
    text: string;
    customer_name?: string;
    tone: ResponseTone;
  },
  handlers: StreamHandlers,
  signal: AbortSignal
): Promise<void> {
  const res = await fetchWith429Retry(
    `${API_BASE_URL}/v1/triage/stream`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: params.text,
        customer_name: params.customer_name?.trim() || null,
        tone: params.tone,
      }),
      signal,
    },
    1
  );

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  if (!res.body) {
    throw {
      status: 500,
      error_code: "EMPTY_STREAM",
      message: "Response body stream was empty.",
    } satisfies ApiErrorDetail;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    const parsed = JSON.parse(rawData);

    if (eventName === "metadata") {
      handlers.onMetadata?.(parsed);
    } else if (eventName === "delta") {
      handlers.onDelta?.(parsed.text || "");
    } else if (eventName === "done") {
      handlers.onDone?.(parsed);
    } else if (eventName === "error") {
      handlers.onError?.({
        status: 502,
        error_code: parsed.error_code || "STREAM_ERROR",
        message: parsed.message || "Stream interrupted.",
        request_id: parsed.request_id,
      });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) {
        processFrame(frame);
      }
    }
  }

  if (buffer.trim()) {
    processFrame(buffer);
  }
}
