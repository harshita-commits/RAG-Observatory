import { useEffect, useState } from 'react';
import { request } from './api';
import { TraceDialog } from './telemetry';
import { Badge, ErrorMessage, Heading, Metric, Panel, errorText, fmt, interval, runLabel } from './ui';
import type { Run, Trace } from './types';

type Props = { runs: Run[]; selected: string; select: (id: string) => void; inspect: (id: string) => void };
type View = 'overview' | 'experiments' | 'traces' | 'evaluation' | 'drift' | 'methodology';

function Picker({ runs, selected, select }: Props) {
  return <div className="filters"><label className="filter-label" htmlFor="run-select">Inspect experiment</label><select id="run-select" className="run-select" value={selected} onChange={event => select(event.target.value)}>{runs.map(run => <option value={run.id} key={run.id}>{runLabel(run)} · {run.id.slice(0, 6)}</option>)}</select></div>;
}

function Ledger({ runs, inspect }: Pick<Props, 'runs' | 'inspect'>) {
  return <div className="table-scroll"><table><thead><tr><th>Experiment / run ID</th><th>Recall @ k</th><th>MRR</th><th>nDCG</th><th>p95 latency</th><th>Quality gates</th><th /></tr></thead><tbody>
    {runs.map(run => {
      const gates = Object.values(run.gates), passed = gates.filter(gate => gate.passed).length;
      const latency = run.summary.latency_p95_ms;
      return <tr key={run.id}><td><div className="name">{runLabel(run)}</div><div className="mono">{run.id.slice(0, 12)}</div></td><td>{fmt(interval(run, 'recall_at_k')?.mean)}</td><td>{fmt(interval(run, 'mrr')?.mean)}</td><td>{fmt(interval(run, 'ndcg')?.mean)}</td><td>{fmt(typeof latency === 'number' ? latency : null, 2)} ms</td><td><Badge tone={passed === gates.length ? '' : 'warn'}>{passed} / {gates.length} passed</Badge></td><td><button className="link" onClick={() => inspect(run.id)}>Inspect ↗</button></td></tr>;
    })}
  </tbody></table></div>;
}

function RecallChart({ runs, selected }: { runs: Run[]; selected: string }) {
  const width = 570, height = 230, left = 42, right = 20, top = 20, innerHeight = 163;
  const y = (value: number) => top + (1 - value) * innerHeight;
  return <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Mean retrieval recall and 95 percent bootstrap confidence intervals by experiment">
    {[0, 0.25, 0.5, 0.75, 1].map(value => <g key={value}><line className="axis" x1={left} x2={width - right} y1={y(value)} y2={y(value)} /><text x={left - 10} y={y(value) + 3} textAnchor="end">{value.toFixed(2)}</text></g>)}
    {runs.map((run, i) => { const x = left + (width - left - right) * (i + 0.5) / runs.length, metric = interval(run, 'recall_at_k'); return metric && <g key={run.id}><rect x={x - 17} y={y(metric.mean)} width="34" height={innerHeight * metric.mean} fill={run.id === selected ? '#2e8975' : '#b6d5c6'} rx="3" /><line x1={x} x2={x} y1={y(metric.low)} y2={y(metric.high)} stroke="#264b42" /><path d={`M${x - 5},${y(metric.low)}h10 M${x - 5},${y(metric.high)}h10`} stroke="#264b42" /><text x={x} y={height - 27} textAnchor="middle">{run.config.strategy.toUpperCase()}</text><text x={x} y={height - 12} textAnchor="middle">k={run.config.top_k}</text></g>; })}
  </svg>;
}

function Overview(props: Props & { run: Run; showExperiments: () => void }) {
  const { run, runs, selected, inspect, showExperiments } = props;
  const external = run.config.mode === 'external', latency = run.summary.latency_p95_ms;
  const cohort = runs.filter(item => item.dataset_sha256 === run.dataset_sha256 && item.config.split === run.config.split && item.config.mode === run.config.mode && item.config.ragas === run.config.ragas).slice(0, 9).reverse();
  const recall = interval(run, 'recall_at_k');
  return <><Heading label="EVALUATION WORKSPACE" title="Understand every answer." description="Measure retrieval quality, compare experiments, and follow the evidence through your RAG pipeline." action={<button className="primary" onClick={showExperiments}>Explore experiments ↗</button>} />
    <div className="notice"><span>{external ? 'External pipeline evaluation · Supplied answers and contexts. Retrieval and generation remain in your project.' : run.config.mode === 'offline' ? 'Offline research mode · Extractive answers. Lexical proxies are separate from RAGAS judge metrics.' : 'Live provider mode · Provider-backed generation. Judge requests are enabled only when RAGAS is selected.'}</span><span>{runs.length} experiments recorded</span></div>
    <Picker {...props} />
    <div className="metrics"><Metric title="RETRIEVAL RECALL @ K" value={fmt(recall?.mean)} note={`95% CI ${fmt(recall?.low)} – ${fmt(recall?.high)}`} /><Metric title="MEAN RECIPROCAL RANK" value={fmt(interval(run, 'mrr')?.mean)} note="First relevant document rank" /><Metric title={external ? 'EVALUATION LATENCY · P95' : 'REQUEST LATENCY · P95'} value={`${fmt(typeof latency === 'number' ? latency : null, 2)} ms`} note={external ? 'Measured evaluation time only; excludes your pipeline' : 'Measured wall time · includes evaluator'} /><Metric title="RAGAS FAITHFULNESS" value={fmt(interval(run, 'ragas_faithfulness')?.mean)} note={run.config.ragas ? 'LLM judge · answerable cases' : 'Not evaluated · enable live RAGAS'} /></div>
    <div className="grid-2"><Panel title="Retrieval performance" description="Same split and evaluation mode · mean with 95% bootstrap CI" action={<Badge tone="neutral">{run.config.split}</Badge>}><div className="panel-body"><RecallChart runs={cohort} selected={selected} /></div></Panel>
      <Panel title="Quality by query type" description="Recall on answerable cases · selected experiment"><div className="panel-body">{Object.entries(run.slices).map(([name, values]) => <div className="bar-row" key={name}><span>{name}</span><div className="track"><div className="fill" style={{ width: `${100 * (values.recall_at_k?.mean ?? 0)}%` }} /></div><span className="mono">{fmt(values.recall_at_k?.mean, 2)}</span></div>)}<p className="page-note">Unanswerable queries use abstention accuracy: {interval(run, 'abstention_accuracy') ? `${fmt((interval(run, 'abstention_accuracy')?.mean ?? 0) * 100, 1)}%` : '—'}. Slice sizes are small.</p></div></Panel></div>
    <Panel title="Experiment ledger" description="Versioned configurations, measured outcomes, and explicit release gates" action={<button className="link" onClick={showExperiments}>View all →</button>}><Ledger runs={runs.slice(0, 5)} inspect={inspect} /></Panel><p className="page-note">Confidence intervals reflect this question set; they do not establish production performance.</p></>;
}

function Experiments({ runs, inspect }: Props) {
  const [baseline, setBaseline] = useState(runs[0]?.id ?? ''), [candidate, setCandidate] = useState(runs[1]?.id ?? runs[0]?.id ?? '');
  const [result, setResult] = useState<{ paired_delta: { mean: number; low: number; high: number; n: number }; interpretation: string } | null>(null);
  const [error, setError] = useState('');
  async function compare() {
    try { setError(''); setResult(null); setResult(await request(`/compare?baseline=${encodeURIComponent(baseline)}&candidate=${encodeURIComponent(candidate)}`)); }
    catch (reason) { setError(errorText(reason)); }
  }
  return <><Heading label="EXPERIMENT TRACKING" title="Evidence over intuition." description="Compare retrieval strategies with a paired bootstrap. Select a configuration on dev, then evaluate it once on test." />
    <Panel title="Experiment ledger" description="Runs are persisted locally. MLflow-enabled runs also publish parameters, artifacts, metrics and traces."><Ledger runs={runs} inspect={inspect} /></Panel><div className="section-gap" />
    <Panel title="Paired comparison" description="Candidate minus baseline · retrieval recall @ k"><div className="panel-body"><div className="filters"><label htmlFor="baseline">Baseline</label><select id="baseline" value={baseline} onChange={event => setBaseline(event.target.value)}>{runs.map(run => <option key={run.id} value={run.id}>{runLabel(run)} / {run.id.slice(0, 6)}</option>)}</select><label htmlFor="candidate">Candidate</label><select id="candidate" value={candidate} onChange={event => setCandidate(event.target.value)}>{runs.map(run => <option key={run.id} value={run.id}>{runLabel(run)} / {run.id.slice(0, 6)}</option>)}</select><button className="primary" onClick={() => { void compare(); }}>Compare runs</button></div><ErrorMessage message={error} />
      {result && <div className="stat-result"><span className="eyebrow">PAIRED RECALL DELTA</span><strong>{result.paired_delta.mean >= 0 ? '+' : ''}{fmt(result.paired_delta.mean)}</strong><p>95% CI [{fmt(result.paired_delta.low)}, {fmt(result.paired_delta.high)}] · {result.paired_delta.n} paired answerable questions</p><p>{result.interpretation}</p><p>{result.paired_delta.low > 0 ? 'The interval is above zero for this benchmark.' : result.paired_delta.high < 0 ? 'The candidate regresses on this benchmark.' : 'The interval includes zero; the direction remains uncertain.'}</p></div>}</div></Panel></>;
}

function ExperimentTraces(props: Props & { run: Run }) {
  const [items, setItems] = useState<Trace[] | null>(null), [trace, setTrace] = useState<Trace | null>(null);
  const [search, setSearch] = useState(''), [filter, setFilter] = useState('all'), [error, setError] = useState('');
  useEffect(() => {
    let active = true; setItems(null); setError('');
    void request<Trace[]>(`/traces?run=${encodeURIComponent(props.selected)}`).then(value => { if (active) setItems(value); }).catch(reason => { if (active) setError(errorText(reason)); });
    return () => { active = false; };
  }, [props.selected]);
  const matching = items?.filter(item => `${item.question} ${item.case_id} ${item.trace_id}`.toLowerCase().includes(search.toLowerCase()) && (filter === 'all' || (filter === 'flagged' ? item.flags.length : item.status === 'ERROR')));
  async function open(id: string) {
    try { setTrace(await request<Trace>(`/trace/${encodeURIComponent(id)}`)); } catch (reason) { setError(errorText(reason)); }
  }
  return <><Heading label="REQUEST TELEMETRY" title="Follow the evidence." description="Inspect retrieval, generation, guardrail signals, evaluator scores, and their connected span tree." />
    <Picker {...props} /><div className="filters"><input value={search} onChange={event => setSearch(event.target.value)} placeholder="Search questions or request IDs" aria-label="Search questions or request IDs" /><select value={filter} onChange={event => setFilter(event.target.value)} aria-label="Filter requests"><option value="all">All requests</option><option value="flagged">Flagged only</option><option value="error">Errors only</option></select></div>
    <ErrorMessage message={error} /><Panel title="Trace explorer" description={props.run.config.mode === 'external' ? `${items?.length ?? 0} evaluation records · displayed durations measure evaluation only` : `${items?.length ?? 0} requests · select a row to inspect the complete request`}>
      {!matching ? <p className="panel-body">Loading traces…</p> : <div className="table-scroll"><table><thead><tr><th>Request</th><th>Slice</th><th>Recall @ k</th><th>{props.run.config.mode === 'external' ? 'Evaluation duration' : 'Duration'}</th><th>Signals</th><th /></tr></thead><tbody>{matching.length ? matching.map(item => <tr key={item.trace_id}><td><div className="name">{item.question}</div><span className="mono">{item.case_id} / {item.trace_id.slice(0, 10)}</span></td><td><Badge tone="neutral">{item.slice}</Badge></td><td>{fmt(item.metrics.recall_at_k)}</td><td>{fmt(item.latency_ms, 2)} ms</td><td>{item.status === 'ERROR' ? <Badge tone="error">{item.error_type}</Badge> : item.flags.length ? item.flags.map(flag => <Badge key={flag} tone="warn">{flag.replaceAll('_', ' ')}</Badge>) : <Badge>No flags</Badge>}</td><td><button className="link" onClick={() => { void open(item.trace_id); }}>Inspect →</button></td></tr>) : <tr><td colSpan={6}>No matching requests.</td></tr>}</tbody></table></div>}</Panel>
    <TraceDialog trace={trace} close={() => setTrace(null)} /></>;
}

function Evaluation(props: Props & { run: Run }) {
  const { run } = props;
  const names: Record<string, string> = { recall_at_k: 'Retrieval recall @ k', mrr: 'Mean reciprocal rank', ndcg: 'Normalized DCG', lexical_f1_proxy: 'Lexical F1 proxy', citation_validity_proxy: 'Citation ID validity proxy', abstention_accuracy: 'Unanswerable abstention accuracy', ragas_faithfulness: 'RAGAS · Faithfulness', ragas_answer_relevancy: 'RAGAS · Response relevancy', ragas_context_recall: 'RAGAS · Context recall' };
  return <><Heading label="BENCHMARK EVALUATION" title="Quality, with context." description="Separate retrieval labels, lexical diagnostics, and LLM judge scores. Missing scores stay missing." /><Picker {...props} />
    <Panel title="Metric estimates" description="95% percentile bootstrap interval · 2000 draws · seed 42"><div className="table-scroll"><table><thead><tr><th>Metric</th><th>Mean</th><th>95% confidence interval</th><th>N</th><th>Source</th></tr></thead><tbody>{Object.entries(names).map(([key, name]) => { const value = interval(run, key); return <tr key={key}><td>{name}</td><td>{fmt(value?.mean)}</td><td>{value ? `${fmt(value.low)} – ${fmt(value.high)}` : 'Not evaluated'}</td><td>{value?.n ?? '—'}</td><td><Badge tone={key.includes('proxy') ? 'warn' : 'neutral'}>{key.startsWith('ragas') ? 'LLM judge' : key.includes('proxy') ? 'Heuristic' : 'Authored labels'}</Badge></td></tr>; })}</tbody></table></div></Panel>
    <div className="section-gap" /><div className="grid-2"><Panel title="Release gates" description="Demonstration thresholds, not production certification"><div className="panel-body">{Object.entries(run.gates).map(([key, gate]) => <div className="split" style={{ justifyContent: 'space-between', margin: '12px 0' }} key={key}><span>{key.replaceAll('_', ' ')} <small className="muted">({gate.threshold})</small></span><Badge tone={gate.passed ? '' : 'warn'}>{gate.passed ? 'Passed' : 'Failed'}</Badge></div>)}</div></Panel>
      <Panel title="Usage accounting" description="Generator usage only · evaluator costs are not included"><div className="panel-body prose">{run.config.mode === 'external' ? <p>Generation usage and cost are not collected by this adapter. Caller-reported pipeline p95: {typeof run.summary.source_pipeline_p95_ms === 'number' ? fmt(run.summary.source_pipeline_p95_ms, 2) : '—'} ms ({typeof run.summary.source_latency_n === 'number' ? run.summary.source_latency_n : 0} reported records). Span timings measure Observatory evaluation only.</p> : <><p>Input: <strong>{typeof run.summary.input_tokens === 'number' ? run.summary.input_tokens : '—'}</strong> tokens<br />Output: <strong>{typeof run.summary.output_tokens === 'number' ? run.summary.output_tokens : '—'}</strong> tokens<br />Generator cost: <strong>{typeof run.summary.generator_cost_usd === 'number' ? `$${fmt(run.summary.generator_cost_usd, 6)}` : 'Unpriced'}</strong></p><p>{run.config.mode === 'offline' ? 'Offline counts use a word tokenizer as a labeled estimate. No provider calls are made.' : 'Live token counts come from provider usage. Supply model-specific input/output rates to estimate generation cost.'}</p></>}</div></Panel></div></>;
}

function Drift() {
  const [data, setData] = useState<{ warning: string; psi: { bins: string[]; reference: number[]; current: number[]; value: number; reference_n: number; current_n: number } } | null>(null), [error, setError] = useState('');
  useEffect(() => { void request<typeof data>('/drift').then(setData).catch(reason => setError(errorText(reason))); }, []);
  if (!data) return error ? <ErrorMessage message={error} /> : <p>Loading distribution…</p>;
  return <><Heading label="DISTRIBUTION DIAGNOSTICS" title="Watch what changes." description="Inspect cohort differences before interpreting changes in evaluation quality." /><div className="notice"><strong>{data.warning}</strong></div><div className="metrics"><Metric title="QUERY LENGTH · PSI" value={fmt(data.psi.value)} note="Fixed bins · 0.5 pseudocount" /><Metric title="REFERENCE COHORT" value={data.psi.reference_n} note="Authored dev questions" /><Metric title="CURRENT COHORT" value={data.psi.current_n} note="Authored held-out test questions" /><Metric title="PRODUCTION TELEMETRY" value="—" note="No production traffic connected" /></div>
    <Panel title="Query-length distribution" description="Fraction of content-token lengths in fixed bins"><div className="panel-body">{data.psi.bins.map((bin, i) => <div className="bar-row" key={bin}><span>{bin} tokens</span><div><div className="track" style={{ marginBottom: 5 }}><div className="fill" style={{ width: `${(data.psi.reference[i] ?? 0) * 100}%` }} /></div><div className="track"><div className="fill" style={{ width: `${(data.psi.current[i] ?? 0) * 100}%`, background: '#d3ac77' }} /></div></div><span className="mono">{fmt((data.psi.current[i] ?? 0) * 100, 1)}%</span></div>)}<div className="legend"><span><i className="teal" />Dev split</span><span><i className="sand" />Test split</span></div></div></Panel></>;
}

function Methodology({ run }: { run: Run }) {
  return <><Heading label="RESEARCH NOTES" title="Built to be inspected." description="A small, reproducible foundation for a serious LLM evaluation workflow." /><div className="method-grid">
    <Panel title="01 / Retrieval experiments" description="No answers or relevance labels enter the retriever."><div className="panel-body prose"><p>{run.config.mode === 'external' ? 'This run evaluates supplied predictions from the caller’s pipeline. Observatory did not build or invoke its retriever.' : `Compare TF-IDF cosine, BM25 and reciprocal rank fusion. Index statistics are fitted only on the selected evidence corpus (${run.dataset?.documents ?? 16} chunks), without evaluation labels.`}</p><p>Sweep k on dev, then run the chosen configuration on the held-out test split.</p></div></Panel>
    <Panel title="02 / Statistical evaluation" description="Authored relevance judgments and reference answers."><div className="panel-body prose"><p>Recall @ k measures document coverage. MRR measures the first relevant rank; nDCG measures ranking utility. Unanswerable cases are excluded from retrieval averages and scored for abstention separately.</p><p>Confidence intervals use question-level percentile bootstrap with 2000 draws, seed 42. Comparisons resample paired question deltas. Tiny cohorts limit the conclusions.</p></div></Panel>
    <Panel title="03 / MLflow and RAGAS" description="Two integrations with distinct roles."><div className="panel-body prose"><p>MLflow logs experiment parameters, fingerprints, aggregate metrics, artifacts and spans. RAGAS evaluates faithfulness, response relevancy and context recall using a configured LLM judge and embeddings. Offline lexical F1 and citation ID validity are diagnostics, not semantic faithfulness.</p><p><a href="https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/manual-tracing/" target="_blank" rel="noreferrer">MLflow tracing docs ↗</a> · <a href="https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/" target="_blank" rel="noreferrer">Pinned RAGAS API docs ↗</a></p></div></Panel>
    <Panel title="04 / Provenance and limits" description="Prototype for research and portfolio demonstrations."><div className="panel-body prose"><p>Dataset SHA-256:</p><pre>{run.dataset_sha256}</pre><p>Code SHA-256:</p><pre>{run.code_sha256}</pre><p>Prompt: {run.config.prompt_version} · Python: {run.python}</p><p>Pattern-based input signals are diagnostic only. The redactor covers email addresses and sensitive dictionary keys, not comprehensive PII. Use synthetic data; traces retain questions, evidence and answers locally.</p></div></Panel></div></>;
}

export function ExperimentViews({ view, ...props }: Props & { view: View; showExperiments: () => void }) {
  const run = props.runs.find(item => item.id === props.selected) ?? props.runs[0];
  if (!run) return <><Heading label="EVALUATION WORKSPACE" title="Understand every answer." description="Your local RAG evaluation workspace." /><div className="empty"><h2>Your first experiment starts here.</h2><p>Choose Run experiments in the sidebar to launch a built-in benchmark or import your own documents.</p></div></>;
  if (view === 'overview') return <Overview {...props} run={run} />;
  if (view === 'experiments') return <Experiments {...props} />;
  if (view === 'traces') return <ExperimentTraces {...props} run={run} />;
  if (view === 'evaluation') return <Evaluation {...props} run={run} />;
  if (view === 'drift') return <Drift />;
  return <Methodology run={run} />;
}
