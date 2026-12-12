import type {
  AdaptionDatasetsResponse,
  AdaptionEvaluationResponse,
  AnalyzeRequest,
  AnalyzeResponse,
  AutoScientistLaunchResponse,
  AutoScientistModelItem,
  AutoScientistRunsResponse,
  BatchAnalyzeResponse,
  HealthResponse,
  ImageAnalyzeResponse,
  MetricsResponse,
  PresetsResponse,
} from '../types/api';

const RAW_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.PROD ? '' : 'http://127.0.0.1:8000');

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function formatFastApiDetail(status: number, body: unknown): string {
  if (body && typeof body === 'object' && 'detail' in body) {
    const rawDetail = (body as { detail: unknown }).detail;
    if (typeof rawDetail === 'string' && rawDetail.trim()) {
      return rawDetail;
    }
    if (Array.isArray(rawDetail)) {
      const messages = rawDetail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            const loc = Array.isArray((item as { loc?: unknown }).loc)
              ? (item as { loc: unknown[] }).loc.slice(1).join('.')
              : '';
            const msg = String((item as { msg: unknown }).msg);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return JSON.stringify(item);
        })
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join('; ');
      }
    }
  }

  switch (status) {
    case 400:
      return 'Bad request: invalid input or unsupported file format.';
    case 413:
      return 'Payload too large: exceeds server upload or batch row limit.';
    case 415:
      return 'Unsupported media type: expected application/json or multipart/form-data.';
    case 422:
      return 'Validation error: verify required fields and payload structure.';
    case 503:
      return 'Forensic model engine is initializing or artifacts are unavailable (HTTP 503).';
    default:
      return `Request failed with HTTP ${status}.`;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : 'Network connection failed';
    throw new ApiError(
      0,
      `Unable to reach VERIFIRE API at ${API_BASE_URL} (${msg}). Verify FastAPI is running.`,
    );
  }

  const contentType = response.headers.get('content-type') ?? '';
  let parsed: unknown = null;
  if (contentType.includes('application/json')) {
    try {
      parsed = await response.json();
    } catch {
      parsed = null;
    }
  } else {
    const text = await response.text().catch(() => '');
    if (text) {
      parsed = { detail: text };
    }
  }

  if (!response.ok) {
    throw new ApiError(
      response.status,
      formatFastApiDetail(response.status, parsed),
    );
  }

  return parsed as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function getMetrics(): Promise<MetricsResponse> {
  return requestJson<MetricsResponse>('/api/metrics');
}

export function getPresets(): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>('/api/presets');
}

export function analyzePosting(
  payload: AnalyzeRequest,
): Promise<AnalyzeResponse> {
  return requestJson<AnalyzeResponse>('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function analyzeImage(
  file: File,
  metadata?: Partial<AnalyzeRequest>,
): Promise<ImageAnalyzeResponse> {
  const formData = new FormData();
  formData.append('file', file);
  if (metadata?.title) formData.append('title', metadata.title);
  if (metadata?.company) formData.append('company', metadata.company);
  if (metadata?.recruiter_email) {
    formData.append('recruiter_email', metadata.recruiter_email);
  }
  if (metadata?.application_url) {
    formData.append('application_url', metadata.application_url);
  }
  if (metadata?.salary_text) {
    formData.append('salary_text', metadata.salary_text);
  }
  if (metadata?.location) formData.append('location', metadata.location);
  if (metadata?.description) {
    formData.append('description', metadata.description);
  }

  return requestJson<ImageAnalyzeResponse>('/api/analyze-image', {
    method: 'POST',
    body: formData,
  });
}

export function analyzeBatchJson(
  postings: AnalyzeRequest[],
): Promise<BatchAnalyzeResponse> {
  return requestJson<BatchAnalyzeResponse>('/api/analyze-batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ postings }),
  });
}

export function analyzeBatchCsv(file: File): Promise<BatchAnalyzeResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return requestJson<BatchAnalyzeResponse>('/api/analyze-batch', {
    method: 'POST',
    body: formData,
  });
}

export function getAdaptionDatasets(): Promise<AdaptionDatasetsResponse> {
  return requestJson<AdaptionDatasetsResponse>('/api/adaption/datasets');
}

export function getAdaptionEvaluation(
  datasetId: string,
): Promise<AdaptionEvaluationResponse> {
  return requestJson<AdaptionEvaluationResponse>(
    `/api/adaption/datasets/${encodeURIComponent(datasetId)}/evaluation`,
  );
}

export function getAutoScientistRuns(): Promise<AutoScientistRunsResponse> {
  return requestJson<AutoScientistRunsResponse>(
    '/api/adaption/autoscientist/runs',
  );
}

export function getAutoScientistModels(): Promise<AutoScientistModelItem[]> {
  return requestJson<AutoScientistModelItem[]>(
    '/api/adaption/autoscientist/models',
  );
}

export function launchAutoScientistRun(
  datasetId: string,
  model: string,
  maxIterations = 3,
): Promise<AutoScientistLaunchResponse> {
  return requestJson<AutoScientistLaunchResponse>(
    '/api/adaption/autoscientist/launch',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset_id: datasetId,
        model,
        max_iterations: maxIterations,
      }),
    },
  );
}
