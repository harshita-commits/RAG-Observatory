import { describe, expect, it } from 'vitest';
import { traceQuery } from './trace-query';

describe('application trace drill-down', () => {
  it('preserves overview filters and encodes search values', () => {
    const query = traceQuery({ since: '2026-01-01T00:00:00Z', signal: 'uncited', project: 'project & one', model: 'model/a' }, 'hello & world', 'ERROR', '', 0);
    expect(Object.fromEntries(query)).toEqual({ limit: '100', search: 'hello & world', since: '2026-01-01T00:00:00Z', signal: 'uncited', project: 'project & one', model: 'model/a', status: 'ERROR' });
    expect(query.toString()).toContain('project=project+%26+one');
  });

  it('overrides the overview start when a relative period is selected', () => {
    const query = traceQuery({ since: '2026-01-01T00:00:00Z' }, '', '', '7', Date.parse('2026-01-20T12:00:00Z'));
    expect(query.get('since')).toBe('2026-01-13T12:00:00.000Z');
    expect(query.has('status')).toBe(false);
  });
});
