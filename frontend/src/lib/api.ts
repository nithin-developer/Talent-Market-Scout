import type {
  AnalysisStatusResponse,
  HealthResponse,
  HiringRequestPayload,
} from '@/types/scout'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '/api/v1'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  })
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const err = (await res.json()) as { detail?: string }
      if (err?.detail) detail = err.detail
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${API_BASE}/health`)
}

export function startAnalysis(
  payload: HiringRequestPayload,
): Promise<AnalysisStatusResponse> {
  return requestJson<AnalysisStatusResponse>(`${API_BASE}/analysis`, {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function resumeAnalysis(
  runId: string,
  answers: Record<string, string>,
): Promise<AnalysisStatusResponse> {
  return requestJson<AnalysisStatusResponse>(`${API_BASE}/analysis/${runId}/resume`, {
    method: 'POST',
    body: JSON.stringify({ answers }),
  })
}
