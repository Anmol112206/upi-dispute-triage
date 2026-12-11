import { NextRequest } from "next/server";

export const dynamic = "force-dynamic";

const BACKEND_BASE_URL = (
  process.env.BACKEND_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://localhost:8000"
).replace(/\/$/, "");

const FORWARDED_RES_HEADERS = [
  "content-type",
  "cache-control",
  "connection",
  "x-accel-buffering",
  "x-initial-model",
  "x-final-model",
  "x-escalated",
  "x-repair-attempts",
  "x-grounding-passed",
  "x-coalesced-waiters",
  "x-idempotency-hit",
  "x-input-tokens",
  "x-cached-tokens",
  "x-output-tokens",
  "x-cost-inr",
  "x-latency-ms",
  "x-request-id",
  "retry-after",
];

async function proxyRequest(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  const { path } = await context.params;
  const targetUrl = `${BACKEND_BASE_URL}/${path.join("/")}${req.nextUrl.search}`;

  const reqHeaders = new Headers();
  for (const headerName of ["content-type", "idempotency-key", "x-request-id"]) {
    const val = req.headers.get(headerName);
    if (val) reqHeaders.set(headerName, val);
  }

  const init: RequestInit & { duplex?: "half" } = {
    method: req.method,
    headers: reqHeaders,
    signal: req.signal,
    cache: "no-store",
  };

  if (req.method !== "GET" && req.method !== "HEAD") {
    init.body = await req.text();
  }

  try {
    const upstream = await fetch(targetUrl, init);
    const resHeaders = new Headers();
    for (const h of FORWARDED_RES_HEADERS) {
      const val = upstream.headers.get(h);
      if (val !== null) resHeaders.set(h, val);
    }

    return new Response(upstream.body, {
      status: upstream.status,
      headers: resHeaders,
    });
  } catch (err) {
    return Response.json(
      {
        error_code: "BACKEND_UNREACHABLE",
        message: `Could not reach backend at ${BACKEND_BASE_URL}: ${
          err instanceof Error ? err.message : "connection failed"
        }`,
      },
      { status: 502 }
    );
  }
}

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  return proxyRequest(req, context);
}

export async function POST(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  return proxyRequest(req, context);
}
