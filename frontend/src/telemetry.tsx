import { useEffect, useRef, useState } from 'react';
import { request } from './api';
import { Badge, ErrorMessage, Heading, Metric, Panel, errorText, fmt, seconds, share } from './ui';
import { traceQuery } from './trace-query';
import type { ApplicationTrace, ApplicationTraceDetail, Signal, Statistics, Trace, TraceFilter, TraceGroup, TraceMetrics } from './types';

const signalNames: Record<Signal, string> = { uncited: 'Answers without sources', unknown: '"I don’t know" answers', cut_off: 'Cut-off answers' };

function TraceLink({ filter, open }: { filter: TraceFilter; open: (filter: TraceFilter) => void }) {
  return <button className="link" onClick={() => open(filter)}>View traces →</button>;
}

type Series = { name: string; color: string; value: (day: Partial<Statistics>) => number | null | undefined };

function DailyChart({ days, series, name, format, stacked = false }: {
  days: ({ key: string } & Partial<Statistics>)[];
  series: Series[];
  name: string;
  format: (value: number) => string;
  stacked?: boolean;
}) {
  const width = 570, height = 200, left = 52, top = 14, innerHeight = 160;
  const slot = (width - left - 10) / days.length;
  const barWidth = Math.min(stacked ? slot * 0.7 : slot * 0.8 / series.length, 34);
  const total = (day: Partial<Statistics>) => stacked ? series.reduce((sum, item) => sum + (item.value(day) ?? 0), 0) : Math.max(...series.map(item => item.value(day) ?? 0));
  const max = Math.max(...days.map(total)) || 1;
  const y = (value: number) => top + (1 - value / max) * innerHeight;
  return <><svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={name}>
    {[0, 0.5, 1].map(fraction => <g key={fraction}><line className="axis" x1={left} x2={width - 10} y1={y(fraction * max)} y2={y(fraction * max)} /><text x={left - 8} y={y(fraction * max) + 3} textAnchor="end">{format(fraction * max)}</text></g>)}
    {days.map((day, index) => {
      const middle = left + slot * (index + 0.5);
      let base = 0;
      return <g key={day.key}>{series.map((item, n) => {
        const value = item.value(day) ?? 0;
        const x = stacked ? middle - barWidth / 2 : middle + (n - series.length / 2) * barWidth;
        const bottom = base; if (stacked) base += value;
        return value ? <rect key={item.name} x={x} y={y(bottom + value)} width={barWidth * 0.92} height={innerHeight * value / max} fill={item.color} rx="2"><title>{`${day.key} · ${item.name}: ${format(value)}`}</title></rect> : null;
      })}{index % Math.ceil(days.length / 8) === 0 && <text x={middle} y={height - 8} textAnchor="middle">{day.key.slice(5)}</text>}</g>;
    })}
  </svg><div className="legend">{series.map(item => <span key={item.name}><i style={{ background: item.color }} />{item.name}</span>)}</div></>;
}

function Groups({ title, groups, filter, open }: { title: string; groups: TraceGroup[]; filter?: (group: TraceGroup) => TraceFilter; open: (filter: TraceFilter) => void }) {
  return <div className="table-scroll"><table><thead><tr><th>{title}</th><th>Requests</th><th>Errors</th><th>Typical time</th><th>Typical TTFT</th><th>Tokens</th><th /></tr></thead><tbody>
    {groups.length ? groups.map(group => <tr key={group.key}><td className="name">{group.key}</td><td>{group.requests}</td><td>{share(group.errors, group.requests)}</td><td>{seconds(group.duration_p50_ms)}</td><td>{seconds(group.ttft_p50_ms)}</td><td>{group.token_requests ? (group.input_tokens + group.output_tokens).toLocaleString() : '—'}</td><td>{filter && <TraceLink filter={filter(group)} open={open} />}</td></tr>) : <tr><td colSpan={7}>Nothing recorded in this period.</td></tr>}
  </tbody></table></div>;
}

export function Live({ admin, open }: { admin: boolean; open: (filter: TraceFilter) => void }) {
  const [period, setPeriod] = useState(7);
  const [metrics, setMetrics] = useState<TraceMetrics | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    setMetrics(null); setError('');
    void request<TraceMetrics>(`/application-metrics?days=${period}&utc_offset=${-new Date().getTimezoneOffset()}`)
      .then(result => { if (active) setMetrics(result); })
      .catch(reason => { if (active) setError(errorText(reason)); });
    return () => { active = false; };
  }, [period]);
  const heading = <Heading label="LIVE OVERVIEW" title="How is it going?" description={`${admin ? 'Everyone’s requests, because you are an admin.' : 'Your own requests.'} Times and scores cover successful requests.`}
    action={<select aria-label="Period" value={period} onChange={event => setPeriod(Number(event.target.value))}><option value={1}>Today</option><option value={7}>Last 7 days</option><option value={30}>Last 30 days</option><option value={90}>Last 90 days</option></select>} />;
  if (!metrics) return <>{heading}{error ? <ErrorMessage message={error} /> : <p>Loading metrics…</p>}</>;
  const { total: t, since } = metrics;
  const recorded = new Map(metrics.days.map(day => [day.key, day]));
  const days = Array.from({ length: period }, (_, i) => {
    const key = new Date(Date.parse(metrics.first_day) + i * 86400000).toISOString().slice(0, 10);
    return recorded.get(key) ?? { key };
  });
  const slowest = (value: number | null) => value == null ? 'Not recorded in this period' : `Slowest 5% take over ${seconds(value)}`;
  const thousands = (value: number) => Math.round(value).toLocaleString();
  const count = (value: number) => Number.isInteger(value) ? String(value) : value.toFixed(1);
  return <>{heading}<div className="metrics">
    <Metric title="REQUESTS" value={t.requests} note={metrics.users ? `${metrics.users.length} active users` : 'In this period'}>{t.requests > 0 && <TraceLink filter={{ since }} open={open} />}</Metric>
    <Metric title="ERROR RATE" value={share(t.errors, t.requests)} note={`${t.errors} of ${t.requests} requests`}>{t.errors > 0 && <TraceLink filter={{ since, status: 'ERROR' }} open={open} />}</Metric>
    <Metric title="RESPONSE TIME" value={seconds(t.duration_p50_ms)} note={slowest(t.duration_p95_ms)} />
    <Metric title="TIME TO FIRST TOKEN" value={seconds(t.ttft_p50_ms)} note={`${slowest(t.ttft_p95_ms)}${t.ttft_requests ? ` · recorded by ${t.ttft_requests} of ${t.requests}` : ''}`} />
    <Metric title="SEARCH TIME" value={seconds(t.search_p50_ms)} note="Finding matching passages" />
    <Metric title="ANSWER TIME" value={seconds(t.answer_p50_ms)} note="Waiting for and writing the answer" />
    <Metric title="WRITING SPEED" value={t.tokens_per_second == null ? '—' : `${fmt(t.tokens_per_second, 0)} tokens/s`} note="After the first token" />
    <Metric title="TOKENS PER REQUEST" value={t.token_requests ? thousands((t.input_tokens + t.output_tokens) / t.token_requests) : '—'} note={`${thousands(t.input_tokens)} in · ${thousands(t.output_tokens)} out in total`} />
    {(['uncited', 'unknown', 'cut_off'] as Signal[]).map(signal => {
      const whole = signal === 'cut_off' ? t.finished : t.answers;
      return <Metric key={signal} title={signalNames[signal].toUpperCase()} value={share(t[signal], whole)} note={`${t[signal]} of ${whole} ${signal === 'cut_off' ? 'requests hit the length limit' : 'document chat answers'}`}>{t[signal] > 0 && <TraceLink filter={{ since, signal }} open={open} />}</Metric>;
    })}
    <Metric title="SEARCH MATCH SCORE" value={fmt(t.match_score, 2)} note="Best passage per question, document chat" />
  </div>
  <div className="grid-2"><Panel title="Requests per day" description="Hover over a bar for its value"><div className="panel-body"><DailyChart days={days} name="Requests per day" format={count} stacked series={[{ name: 'Succeeded', color: '#2b8c7c', value: d => (d.requests ?? 0) - (d.errors ?? 0) }, { name: 'Failed', color: '#c96c68', value: d => d.errors }]} /></div></Panel>
    <Panel title="Errors by type" description="Innermost failing step"><div className="panel-body">{metrics.error_types.length ? metrics.error_types.map(e => <div className="split" style={{ justifyContent: 'space-between', margin: '12px 0' }} key={e.key}><span>{['GeneratorExit', 'KeyboardInterrupt', 'CancelledError'].includes(e.key) ? `Stopped by the caller (${e.key})` : e.key === 'Unknown' ? 'No failing step recorded' : e.key}</span><Badge tone="error">{e.requests}</Badge></div>) : <p className="muted">No errors in this period.</p>}</div></Panel></div>
  <div className="grid-2"><Panel title="Speed per day" description="Typical request, in seconds"><div className="panel-body"><DailyChart days={days} name="Response time and time to first token per day" format={value => fmt(value / 1000, 1)} series={[{ name: 'Response time', color: '#2b8c7c', value: d => d.duration_p50_ms }, { name: 'Time to first token', color: '#d3ac77', value: d => d.ttft_p50_ms }]} /></div></Panel>
    <Panel title="Tokens per day" description="Reported by the model"><div className="panel-body"><DailyChart days={days} name="Tokens per day" format={thousands} stacked series={[{ name: 'Input', color: '#2b8c7c', value: d => d.input_tokens }, { name: 'Output', color: '#d3ac77', value: d => d.output_tokens }]} /></div></Panel></div>
  <Panel title="By project" description="Which application the requests came from"><Groups title="Project" groups={metrics.projects} filter={group => ({ since, project: group.key })} open={open} /></Panel><div className="section-gap" />
  <Panel title="By model" description="Requests that recorded a model"><Groups title="Model" groups={metrics.models} filter={group => ({ since, model: group.key })} open={open} /></Panel>
  {metrics.users && <><div className="section-gap" /><Panel title="By user" description="Visible to admins only · exact user drill-down is not available"><Groups title="User" groups={metrics.users} open={open} /></Panel></>}
  </>;
}

export function TraceDialog({ trace, close }: { trace: Trace | null; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (trace && ref.current && !ref.current.open) ref.current.showModal(); }, [trace]);
  if (!trace) return null;
  const duration = Math.max(trace.latency_ms, 0.001), attempts = trace.model_attempts ?? [], content = trace.content ?? {};
  return <dialog ref={ref} onClose={close}><div className="dialog-top"><strong>Request inspection</strong><button className="quiet" aria-label="Close request inspection" onClick={() => ref.current?.close()}>✕</button></div><div id="trace-detail">
    <div className="eyebrow">{trace.request_id || trace.trace_id} / {trace.case_id}</div><div className="trace-q">{trace.question}</div>
    <div className="answer"><h3>Generated response</h3>{trace.answer || 'No response: pipeline failed.'}</div>
    <div className="trace-grid"><div><h3>Reference answer</h3><p className="prose">{trace.reference}</p></div><div><h3>Request signals</h3>{trace.flags.length ? trace.flags.map(flag => <Badge key={flag} tone="warn">{flag.replaceAll('_', ' ')}</Badge>) : <Badge>No flags</Badge>}
      <p className="mono">{fmt(trace.latency_ms, 3)} ms{attempts.at(-1)?.ttft_ms == null ? '' : ` · TTFT ${fmt(attempts.at(-1)?.ttft_ms, 0)} ms`} · {trace.usage.model} · {trace.usage.token_source} tokens</p></div></div>
    <h3>Captured request content</h3>{Object.keys(content).length ? Object.entries(content).map(([key, value]) => <details key={key}><summary>{key.replaceAll('_', ' ')}</summary><pre>{value}</pre></details>) : <p className="page-note">No content captured.</p>}
    <details><summary>Request metadata</summary><pre>{JSON.stringify(trace.request_metadata ?? {}, null, 2)}</pre></details>
    <h3>Connected span tree</h3>{trace.spans.map(span => { const left = Math.min(100, span.start_ms / duration * 100), width = Math.max(0.3, Math.min(100 - left, span.duration_ms / duration * 100)); return <div className="span-row" key={span.id}><span style={{ paddingLeft: span.parent_id ? 12 : 0 }}>{span.parent_id ? '↳ ' : ''}{span.name}</span><div className="span-track"><div className={`span-fill ${span.status === 'ERROR' ? 'error' : ''}`} style={{ left: `${left}%`, width: `${width}%` }} /></div><span className="span-duration">{fmt(span.duration_ms, 3)} ms</span></div>; })}
    <p className="page-note">Root span {trace.spans[0]?.id ?? 'not recorded'} · parent/child IDs and measured offsets are persisted with every request.</p>
    <div className="trace-grid" style={{ marginTop: 24 }}><div><h3>Retrieval candidates</h3>{trace.retrieval_candidates?.length ? trace.retrieval_candidates.map((candidate, i) => <div className="evidence" key={`${candidate.chunk_id}-${i}`}><strong>#{i + 1} [{candidate.chunk_id}]</strong> <span className="mono">score {fmt(candidate.score, 5)}</span><p>{candidate.text}</p>{candidate.source && <p className="page-note">{candidate.source}</p>}</div>) : <p className="page-note">No retrieval candidates recorded.</p>}</div>
      <div><h3>Model attempts</h3>{attempts.length ? attempts.map((attempt, i) => <div className="evidence" key={i}><strong>Attempt {i + 1}: {attempt.provider || attempt.model || 'unknown'}</strong><p className="mono">{attempt.model} · {fmt(attempt.latency_ms, 2)} ms · {attempt.status || 'OK'}</p>{attempt.provider_request_id && <p>Provider request: {attempt.provider_request_id}</p>}<p>Time to first token (TTFT): {attempt.ttft_ms == null ? '—' : `${fmt(attempt.ttft_ms, 0)} ms`}</p><p>Tokens: {attempt.input_tokens ?? '—'} input / {attempt.output_tokens ?? '—'} output · finish: {attempt.finish_reason || '—'}</p></div>) : <p className="page-note">No provider attempt metadata was reported.</p>}
        <h3>Evaluation</h3>{Object.keys(trace.metrics).length ? Object.entries(trace.metrics).map(([key, value]) => <div className="split" key={key}><span>{key.replaceAll('_', ' ')}</span><strong>{fmt(value)}</strong></div>) : <p className="page-note">{trace.metrics_note || 'No metrics recorded.'}</p>}<details><summary>Inspect span payloads</summary><pre>{JSON.stringify(trace.spans, null, 2)}</pre></details></div></div>
  </div></dialog>;
}

function applicationDetail(t: ApplicationTraceDetail): Trace {
  const attempts = t.model_attempts ?? [], content = { ...t.content };
  t.spans.forEach(span => Object.entries(span.content ?? {}).forEach(([key, value]) => {
    if (content[key] !== value) content[key in content ? `${span.name} ${key}` : key] = value;
  }));
  return {
    trace_id: t.id, request_id: t.id, case_id: t.project, question: content.question || t.name,
    answer: content.answer || (t.status === 'ERROR' ? '' : 'Response content was not captured.'),
    reference: 'Not available: live application requests have no labeled answer.', slice: '', status: t.status,
    flags: [...(t.status === 'ERROR' ? ['pipeline_error'] : []), ...(t.truncated ? ['trace_truncated'] : [])],
    latency_ms: t.duration_ms, usage: { model: attempts.at(-1)?.model || 'model not recorded', token_source: attempts.some(a => a.input_tokens != null || a.output_tokens != null) ? 'provider' : 'no' },
    content, request_metadata: { project: t.project, name: t.name, started_at: t.started_at, status: t.status, ...t.attributes },
    spans: t.spans, retrieval_candidates: t.retrieval_candidates ?? [], model_attempts: attempts, metrics: {},
    metrics_note: 'Not evaluated: quality scores need labeled questions. Submit predictions through Integrations to score this pipeline.',
  };
}

export function ApplicationTraces({ admin, filter, reset }: { admin: boolean; filter: TraceFilter; reset: () => void }) {
  const [search, setSearch] = useState(filter.search ?? ''), [submitted, setSubmitted] = useState(filter.search ?? '');
  const [status, setStatus] = useState(filter.status ?? ''), [days, setDays] = useState('');
  const [items, setItems] = useState<ApplicationTrace[] | null>(null), [error, setError] = useState('');
  const [trace, setTrace] = useState<Trace | null>(null);
  useEffect(() => {
    let active = true;
    const query = traceQuery(filter, submitted, status, days, Date.now());
    setError(''); setItems(null);
    void request<ApplicationTrace[]>(`/application-traces?${query}`).then(value => { if (active) setItems(value); }).catch(reason => { if (active) setError(errorText(reason)); });
    return () => { active = false; };
  }, [filter, submitted, status, days]);
  async function inspect(id: string) {
    try { setTrace(applicationDetail(await request<ApplicationTraceDetail>(`/application-traces/${encodeURIComponent(id)}`))); }
    catch (reason) { setError(errorText(reason)); }
  }
  return <>
    <Heading label="APPLICATION TELEMETRY" title="See your pipeline." description="Inspect instrumented application requests without a benchmark or evaluation run." />
    <div className="notice">Only instrumented stages are shown. Content is captured only when explicitly enabled by your application; missing data is not inferred.</div>
    {filter.since && <div className="notice"><span><strong>{[filter.signal ? signalNames[filter.signal] : status ? 'Errors' : 'Requests', filter.project, filter.model].filter(Boolean).join(' · ')}</strong> since {new Date(filter.since).toLocaleDateString()}</span><button className="link" onClick={reset}>Show all traces</button></div>}
    <form className="filters" onSubmit={event => { event.preventDefault(); setSubmitted(search); }}><input type="search" value={search} onChange={event => setSearch(event.target.value)} placeholder="Search questions, projects or IDs" aria-label="Search traces" /><button className="quiet">Search</button>
      <select aria-label="Status" value={status} onChange={event => setStatus(event.target.value)}><option value="">Any status</option><option value="OK">OK</option><option value="ERROR">Errors only</option></select>
      <select aria-label="Period" value={days} onChange={event => setDays(event.target.value)}><option value="">Any time</option><option value="1">Last 24 hours</option><option value="7">Last 7 days</option><option value="30">Last 30 days</option></select></form>
    <ErrorMessage message={error} />
    <Panel title="Application traces" description={`${admin ? 'Everyone’s traces, because you are an admin' : 'Only you and admins can see these traces'} · latest 100 matches`}>
      {!items ? !error && <p className="panel-body">Loading traces…</p> : items.length ? <div className="table-scroll"><table><thead><tr><th>Request</th>{admin && <th>User</th>}<th>Project</th><th>Started</th><th>Duration</th><th>TTFT</th><th>Model / tokens</th><th>Status</th><th /></tr></thead><tbody>
        {items.map(item => <tr key={item.id}><td><div className="name">{item.question || item.name}</div><span className="mono">{item.id.slice(0, 12)}</span></td>{admin && <td>{item.user || 'No owner'}</td>}<td>{item.project}</td><td>{new Date(item.started_at).toLocaleString()}</td><td>{seconds(item.duration_ms)}</td><td>{seconds(item.ttft_ms)}</td><td>{item.model || '—'}<div className="mono">{item.input_tokens ?? '—'} in / {item.output_tokens ?? '—'} out</div></td><td><Badge tone={item.status === 'ERROR' ? 'error' : ''}>{item.status}</Badge></td><td><button className="link" onClick={() => { void inspect(item.id); }}>Inspect →</button></td></tr>)}</tbody></table></div> : <p className="panel-body muted">No matching traces. Ask a document question, or instrument your application using the tracing quickstart.</p>}
    </Panel><TraceDialog trace={trace} close={() => setTrace(null)} />
  </>;
}
