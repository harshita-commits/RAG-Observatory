import type { ReactNode } from 'react';
import type { Interval, Run } from './types';

export const errorText = (error: unknown) => error instanceof Error ? error.message : 'An unexpected error occurred.';
export const fmt = (value: number | null | undefined, digits = 3) => value == null ? '—' : value.toFixed(digits);
export const seconds = (value: number | null | undefined) => value == null ? '—' : `${fmt(value / 1000, 1)} s`;
export const share = (part: number, whole: number) => whole ? `${(part * 100 / whole).toFixed(0)}%` : '—';

export function interval(run: Run, name: string): Interval | null {
  const value = run.summary[name];
  return value && typeof value === 'object' ? value : null;
}

export function runLabel(run: Run) {
  if (run.config.mode === 'external') return `${run.dataset?.name ?? 'External project'} / supplied outputs · ${run.config.ragas ? 'RAGAS' : 'offline diagnostics'}`;
  return `${run.dataset?.name ?? 'Bundled SaaS'} / ${run.config.strategy.toUpperCase()} · k=${run.config.top_k} · ${run.config.split} · ${run.config.mode}${run.config.ragas ? ' · RAGAS' : ''}`;
}

export function Heading({ label, title, description, action }: { label: string; title: string; description: string; action?: ReactNode }) {
  return <div className="title-row"><div><div className="eyebrow">{label}</div><h1>{title}</h1><p className="subtitle">{description}</p></div>{action}</div>;
}

export function Panel({ title, description, children, action }: { title: string; description: string; children: ReactNode; action?: ReactNode }) {
  return <section className="panel"><div className="panel-head"><div><h2>{title}</h2><p>{description}</p></div>{action}</div>{children}</section>;
}

export function Metric({ title, value, note, children }: { title: string; value: ReactNode; note: string; children?: ReactNode }) {
  return <div className="metric"><div className="label">{title}</div><div className="value">{value}</div><div className="note">{note}</div>{children}</div>;
}

export function Badge({ children, tone = '' }: { children: ReactNode; tone?: string }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function ErrorMessage({ message }: { message: string }) {
  return message ? <p role="alert" className="error-message">{message}</p> : null;
}
