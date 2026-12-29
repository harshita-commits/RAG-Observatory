import type { TraceFilter } from './types';

export function traceQuery(filter: TraceFilter, search: string, status: string, days: string, now: number): URLSearchParams {
  const query = new URLSearchParams({ limit: '100', search });
  for (const [key, value] of Object.entries({ since: filter.since, signal: filter.signal, project: filter.project, model: filter.model })) {
    if (value) query.set(key, value);
  }
  if (status) query.set('status', status);
  if (days) query.set('since', new Date(now - Number(days) * 86400000).toISOString());
  return query;
}
