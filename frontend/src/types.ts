export interface Interval {
  mean: number;
  low: number;
  high: number;
  n: number;
}

export interface Run {
  id: string;
  dataset_sha256: string;
  code_sha256: string;
  python: string;
  dataset?: { name: string; cases: number; documents: number };
  config: { mode: string; strategy: string; top_k: number; split: string; ragas: boolean; prompt_version: string };
  summary: Record<string, Interval | number | null>;
  slices: Record<string, Record<string, Interval | null>>;
  gates: Record<string, { passed: boolean; threshold: number }>;
}

export interface Session {
  email: string;
  admin: boolean;
  formats: string[];
  limits: { file_mib: number; total_upload_mib: number; chunks: number; cases_per_job: number; pending_jobs: number; workers: number };
  capabilities: {
    ragas: boolean; mlflow: boolean; judge_ready: boolean; generation_ready: boolean;
    provider: string; provider_status: string; generator_model: string; judge_model: string; embedding_model: string;
  };
}

export interface Dataset {
  id: string;
  name: string;
  documents: number;
  cases: number;
}

export interface Job {
  id: string;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETE' | 'FAILED' | 'CANCELLED';
  progress: number;
  total: number;
  error: string | null;
  run_id: string | null;
}

export interface Span {
  id: string;
  parent_id?: string | null;
  name: string;
  status: string;
  start_ms: number;
  duration_ms: number;
  content?: Record<string, string>;
}

export interface Attempt {
  provider?: string;
  model?: string;
  latency_ms?: number;
  ttft_ms?: number | null;
  status?: string;
  input_tokens?: number | null;
  output_tokens?: number | null;
  finish_reason?: string | null;
  provider_request_id?: string | null;
}

export interface Trace {
  trace_id: string;
  request_id?: string;
  case_id: string;
  question: string;
  answer: string;
  reference: string;
  slice: string;
  status: string;
  error_type?: string;
  latency_ms: number;
  flags: string[];
  metrics: Record<string, number | null>;
  metrics_note?: string;
  content?: Record<string, string>;
  request_metadata?: Record<string, unknown>;
  usage: { model: string; token_source: string };
  spans: Span[];
  retrieval_candidates?: { chunk_id: string; score: number; text: string; source?: string }[];
  model_attempts?: Attempt[];
}

export interface ApplicationTrace {
  id: string;
  project: string;
  name: string;
  started_at: string;
  duration_ms: number;
  status: 'OK' | 'ERROR';
  user: string | null;
  question: string | null;
  model: string | null;
  ttft_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
}

export interface ApplicationTraceDetail {
  id: string;
  project: string;
  name: string;
  started_at: string;
  duration_ms: number;
  status: string;
  truncated: boolean;
  content?: Record<string, string>;
  attributes?: Record<string, unknown>;
  spans: Span[];
  model_attempts?: Attempt[];
  retrieval_candidates?: Trace['retrieval_candidates'];
}

export type Signal = 'uncited' | 'unknown' | 'cut_off';
export interface TraceFilter {
  since?: string;
  signal?: Signal;
  status?: string;
  project?: string;
  model?: string;
  search?: string;
}

export interface Statistics {
  requests: number;
  errors: number;
  duration_p50_ms: number | null;
  duration_p95_ms: number | null;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  ttft_requests: number;
  search_p50_ms: number | null;
  answer_p50_ms: number | null;
  tokens_per_second: number | null;
  match_score: number | null;
  input_tokens: number;
  output_tokens: number;
  token_requests: number;
  finished: number;
  cut_off: number;
  answers: number;
  unknown: number;
  uncited: number;
}

export interface TraceGroup extends Statistics { key: string }
export interface TraceMetrics {
  first_day: string;
  since: string;
  total: Statistics;
  days: TraceGroup[];
  projects: TraceGroup[];
  models: TraceGroup[];
  error_types: TraceGroup[];
  users: TraceGroup[] | null;
}
