export interface Collection {
  id: string;
  name: string;
  documents: number;
}

export interface Document {
  id: string;
  name: string;
  status: 'QUEUED' | 'PROCESSING' | 'READY' | 'FAILED';
  error: string | null;
  chunks: number;
}

export interface Chunk {
  id: number;
  citation: string;
  text: string;
}

export interface ApiKey {
  id: string;
  name: string;
  created_at: string;
}

export class HttpError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export async function checkResponse(response: Response): Promise<void> {
  if (!response.ok) {
    const body: { error?: string } = await response.json();
    if (response.status === 401) window.dispatchEvent(new Event('observatory:session-expired'));
    throw new HttpError(body.error || `Request failed (${response.status})`, response.status);
  }
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api/v1${path}`, options);
  await checkResponse(response);
  return response.json() as Promise<T>;
}

export async function remove(path: string): Promise<void> {
  const response = await fetch(`/api/v1${path}`, { method: 'DELETE' });
  await checkResponse(response);
}

export async function postEmpty(path: string, body: object): Promise<void> {
  const response = await fetch(`/api/v1${path}`, json(body));
  await checkResponse(response);
}

export function json(body: object): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}
