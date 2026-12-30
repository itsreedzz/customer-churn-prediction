import type {
  BatchPredictionResponse,
  CustomerInput,
  ModelMetadata,
  PredictionResult,
} from '@/types/churn';

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
).replace(/\/$/, '');

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    return data?.detail || `Request gagal (${res.status})`;
  } catch {
    return `Request gagal (${res.status})`;
  }
}

export async function fetchMetadata(): Promise<ModelMetadata> {
  const res = await fetch(`${API_BASE_URL}/metadata`, { cache: 'no-store' });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function predictSingle(
  payload: CustomerInput
): Promise<PredictionResult> {
  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function predictBatch(
  file: File
): Promise<BatchPredictionResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE_URL}/predict-batch`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}