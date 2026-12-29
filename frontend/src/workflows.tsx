import { useCallback, useEffect, useState } from 'react';
import { json, request } from './api';
import { Badge, ErrorMessage, Heading, Panel, errorText } from './ui';
import type { Dataset, Job, Session } from './types';

interface Benchmark {
  name: string;
  documents: { id: string; text: string; source?: string; location?: unknown }[];
  cases: { id: string; split: string; slice: string; question: string; reference: string; relevant_ids: string[] }[];
}

export interface Draft { id: string; text: string }
type Props = {
  session: Session;
  datasets: Dataset[];
  draft: Draft | null;
  setDraft: (draft: Draft | null) => void;
  refreshDatasets: () => Promise<void>;
  inspect: (id: string) => Promise<void>;
};

function DatasetOptions({ datasets }: { datasets: Dataset[] }) {
  return <>{datasets.map(dataset => <option value={dataset.id} key={dataset.id}>{dataset.name} · {dataset.documents} chunks · {dataset.cases} questions · {dataset.id.slice(0, 6)}</option>)}</>;
}

function Integrations({ session }: { session: Session }) {
  const c = session.capabilities;
  return <><div className="switches"><label><input type="checkbox" name="ragas" disabled={!c.ragas || !c.judge_ready} /> RAGAS judge</label><label><input type="checkbox" name="mlflow" disabled={!c.mlflow} /> MLflow tracking</label></div>
    <p className="page-note">{c.provider}: {c.provider_status}. Generator: {c.generator_model}; judge: {c.judge_model}; embeddings: {c.embedding_model}. {c.ragas ? 'RAGAS installed.' : 'Install requirements.txt for RAGAS.'} {c.mlflow ? 'MLflow installed; its server must also be running.' : 'MLflow not installed.'} {c.provider === 'ollama' ? 'Generation and judging use your local Ollama service. MLflow receives experiment evidence when enabled.' : 'Enabled integrations can transmit evidence and incur provider charges.'}</p></>;
}

function useJobs() {
  const [jobs, setJobs] = useState<Job[] | null>(null), [error, setError] = useState('');
  const load = useCallback(async () => {
    try { setJobs(await request<Job[]>('/jobs')); setError(''); }
    catch (reason) { setError(errorText(reason)); }
  }, []);
  useEffect(() => { void load(); const timer = window.setInterval(() => { void load(); }, 2500); return () => window.clearInterval(timer); }, [load]);
  return { jobs, error, load };
}

function Jobs({ data, inspect }: { data: ReturnType<typeof useJobs>; inspect: Props['inspect'] }) {
  const [error, setError] = useState(''), [busy, setBusy] = useState('');
  async function act(job: Job, action: 'cancel' | 'retry') {
    setBusy(job.id); setError('');
    try { await request<Job>(`/jobs/${encodeURIComponent(job.id)}/${action}`, json({})); await data.load(); }
    catch (reason) { setError(errorText(reason)); } finally { setBusy(''); }
  }
  return <div className="panel-body"><ErrorMessage message={error || data.error} />{!data.jobs ? !data.error && <p>Loading jobs…</p> : data.jobs.length ? <div className="table-scroll"><table><thead><tr><th>Job</th><th>Status</th><th>Progress</th><th>Result / error</th></tr></thead><tbody>
    {data.jobs.map(job => { const action = job.status === 'QUEUED' || job.status === 'RUNNING' ? 'cancel' : job.status === 'FAILED' || job.status === 'CANCELLED' ? 'retry' : null, runId = job.run_id; return <tr key={job.id}><td className="mono">{job.id.slice(0, 12)}</td><td><Badge tone={job.status === 'FAILED' ? 'error' : job.status === 'COMPLETE' ? '' : 'neutral'}>{job.status}</Badge></td><td>{job.progress} / {job.total}</td><td>{runId ? <button className="link" onClick={() => { void inspect(runId).catch(reason => setError(errorText(reason))); }}>Inspect results →</button> : job.error || '—'} {action && <button className="link" disabled={busy === job.id} onClick={() => { void act(job, action); }}>{action === 'cancel' ? 'Cancel' : 'Retry'}</button>}</td></tr>; })}
  </tbody></table></div> : <p className="muted">No jobs yet. Configure an experiment above.</p>}</div>;
}

function parseDraft(text: string): Benchmark {
  const value: unknown = JSON.parse(text);
  if (!value || typeof value !== 'object' || !('name' in value) || typeof value.name !== 'string' || !('documents' in value) || !Array.isArray(value.documents) || !value.documents.every(item => item && typeof item === 'object' && typeof item.id === 'string' && typeof item.text === 'string' && (item.source == null || typeof item.source === 'string')) || !('cases' in value) || !Array.isArray(value.cases)) throw new Error('Benchmark must include a name, documents with IDs and text, and cases.');
  return value as Benchmark;
}

function base64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== 'string' || !reader.result.includes(',')) return reject(new Error('Could not read file.'));
      resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    };
    reader.onerror = () => reject(new Error('Could not read file.'));
    reader.readAsDataURL(file);
  });
}

function download(text: string) {
  const data = parseDraft(text), url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a'); link.href = url; link.download = 'benchmark.json'; link.click(); URL.revokeObjectURL(url);
}

export function Workbench(props: Props) {
  const { session, datasets, draft, setDraft, refreshDatasets } = props;
  const jobs = useJobs();
  const [choice, setChoice] = useState(draft?.id || datasets[0]?.id || '');
  const [launchId, setLaunchId] = useState(draft?.id || datasets[0]?.id || '');
  const [topK, setTopK] = useState(() => Math.min(3, datasets.find(dataset => dataset.id === (draft?.id || datasets[0]?.id))?.documents ?? 3));
  const [message, setMessage] = useState(''), [error, setError] = useState(''), [busy, setBusy] = useState(false);
  useEffect(() => {
    const count = datasets.find(dataset => dataset.id === launchId)?.documents;
    if (count) setTopK(value => Math.min(value, count));
  }, [datasets, launchId]);
  let benchmark: Benchmark | null = null;
  if (draft) { try { benchmark = parseDraft(draft.text); } catch { /* The editor may contain incomplete JSON while typing. */ } }
  async function act(run: () => Promise<void>) {
    setError(''); setMessage(''); setBusy(true);
    try { await run(); } catch (reason) { setError(errorText(reason)); } finally { setBusy(false); }
  }
  async function loadDraft(id: string) {
    const value = await request<Benchmark>(`/datasets/${encodeURIComponent(id)}`);
    setDraft({ id, text: JSON.stringify(value, null, 2) });
  }
  return <><Heading label="EXPERIMENT WORKBENCH" title="Run your own study." description="Import documents, review the evidence, label questions, and launch a tracked experiment here." />
    <div className="notice"><span><strong>Local execution</strong> · {session.limits.workers} background worker. Up to {session.limits.pending_jobs} pending jobs, {session.limits.cases_per_job} questions per job, and {session.limits.chunks.toLocaleString()} evidence chunks.</span><span>Progress updates automatically</span></div>
    <ErrorMessage message={error} />{message && <p role="status" className="page-note">{message}</p>}
    <div className="grid-2"><Panel title="1 / Choose or upload a dataset" description="Supported files are normalized to evidence chunks with source locations."><div className="panel-body">
      <label htmlFor="dataset-choice">Registered benchmarks</label><div className="filters"><select id="dataset-choice" value={choice} onChange={event => setChoice(event.target.value)}><DatasetOptions datasets={datasets} /></select><button className="primary" disabled={!choice || busy} onClick={() => { void act(() => loadDraft(choice)); }}>Open benchmark</button></div>
      <label htmlFor="benchmark-file">Or open a labeled benchmark JSON</label><input id="benchmark-file" type="file" accept=".json" onChange={event => {
        const file = event.target.files?.[0]; if (!file) return;
        void act(async () => { const text = await file.text(); parseDraft(text); setDraft({ id: '', text }); });
      }} /><hr />
      <form onSubmit={event => { event.preventDefault(); const data = new FormData(event.currentTarget); const input = event.currentTarget.elements.namedItem('files'); if (!(input instanceof HTMLInputElement)) return; const files = Array.from(input.files ?? []);
        void act(async () => {
          if (files.some(file => file.size > session.limits.file_mib * 1048576) || files.reduce((sum, file) => sum + file.size, 0) > session.limits.total_upload_mib * 1048576) throw new Error(`Upload limit: ${session.limits.file_mib} MiB per file, ${session.limits.total_upload_mib} MiB total`);
          const result = await request<{ id: string; benchmark: Benchmark }>('/uploads', json({ name: data.get('name'), files: await Promise.all(files.map(async file => ({ name: file.name, content_base64: await base64(file) }))), chunk_words: Number(data.get('chunk_words')), overlap_words: Number(data.get('overlap_words')) }));
          setDraft({ id: result.id, text: JSON.stringify(result.benchmark, null, 2) }); await refreshDatasets(); setChoice(result.id); setLaunchId(result.id); setMessage('Documents imported.');
        }); }}>
        <label>New dataset name<input name="name" required defaultValue="My document study" /></label><label>Documents ({session.formats.join(', ')})<input name="files" type="file" multiple required accept={session.formats.join(',')} /></label>
        <div className="form-grid"><label>Chunk words<input name="chunk_words" type="number" defaultValue="300" min="1" max="3000" /></label><label>Overlap words<input name="overlap_words" type="number" defaultValue="50" min="0" /></label></div><button className="primary" disabled={busy}>Import documents</button><p className="page-note">{session.limits.file_mib} MiB per file · {session.limits.total_upload_mib} MiB total. Scanned PDFs need OCR first.</p>
      </form></div></Panel>
      <Panel title="3 / Configure and launch" description="Use dev for selection; reserve test for the chosen configuration."><div className="panel-body"><form onSubmit={event => {
        event.preventDefault(); const data = new FormData(event.currentTarget);
        void act(async () => { const job = await request<Job>('/experiments', json({ dataset_id: data.get('dataset'), strategy: data.get('strategy'), top_k: Number(data.get('top_k')), split: data.get('split'), mode: data.get('mode'), ragas: data.has('ragas'), mlflow: data.has('mlflow') })); setMessage(`Queued job ${job.id.slice(0, 12)}. Follow progress below.`); await jobs.load(); });
      }}>
        <label>Saved benchmark version<select name="dataset" value={launchId} onChange={event => { setLaunchId(event.target.value); const selected = datasets.find(dataset => dataset.id === event.target.value); if (selected) setTopK(value => Math.min(value, selected.documents)); }} required><DatasetOptions datasets={datasets} /></select></label>
        <div className="form-grid"><label>Strategy<select name="strategy"><option value="bm25">BM25</option><option value="tfidf">TF-IDF</option><option value="rrf">Rank fusion (RRF)</option></select></label><label>Top-k<input name="top_k" type="number" min="1" value={topK} onChange={event => setTopK(Number(event.target.value))} required /></label><label>Question split<select name="split"><option>dev</option><option>test</option></select></label><label>Generation<select name="mode"><option value="offline">Offline extractive baseline</option><option value="live" disabled={!session.capabilities.generation_ready}>Live LLM ({session.capabilities.provider} / {session.capabilities.generator_model})</option></select></label></div><Integrations session={session} /><button className="primary" disabled={busy || !launchId}>Run experiment →</button>
      </form><p className="page-note">Upload evidence and add labels before running it. A completed job can still fail quality gates; inspect its report.</p></div></Panel></div>
    <Panel title="2 / Review evidence and author questions" description="Open a benchmark above. Changes are saved as an immutable dataset version."><div className="panel-body">{draft ? <>
      {benchmark && <><div className="filters"><strong>{benchmark.name}</strong><Badge tone="neutral">{benchmark.documents.length} chunks</Badge><Badge tone="neutral">{benchmark.cases.length} labeled questions</Badge><button className="link" onClick={() => { try { download(draft.text); } catch (reason) { setError(errorText(reason)); } }}>Download JSON</button></div>
        <details><summary>Inspect evidence chunks and source locations (first 100)</summary>{benchmark.documents.slice(0, 100).map(document => <div className="evidence" key={document.id}><strong>{document.id}</strong> <span className="mono">{document.source} {JSON.stringify(document.location || {})}</span><p>{document.text}</p></div>)}</details></>}
      <form className="question-form" onSubmit={event => {
        event.preventDefault(); const data = new FormData(event.currentTarget);
        try { const current = parseDraft(draft.text); current.cases.push({ id: String(data.get('id')), split: String(data.get('split')), slice: String(data.get('slice')), question: String(data.get('question')), reference: String(data.get('reference')), relevant_ids: String(data.get('relevant')).split(',').map(item => item.trim()).filter(Boolean) }); setDraft({ ...draft, text: JSON.stringify(current, null, 2) }); event.currentTarget.reset(); setError(''); }
        catch (reason) { setError(errorText(reason)); }
      }}><h3>Add a labeled question</h3><div className="form-grid"><label>Question ID<input name="id" required placeholder="q-dev-001" /></label><label>Split<select name="split"><option>dev</option><option>test</option></select></label><label>Slice<select name="slice"><option>direct</option><option>paraphrase</option><option>multi-hop</option><option>adversarial</option><option>unanswerable</option></select></label><label>Relevant chunk IDs (comma separated)<input name="relevant" /></label></div><label>Question<input name="question" required /></label><label>Reference answer, independently checked against the source<input name="reference" required /></label><button className="quiet">＋ Add question to draft</button></form>
      <details open><summary>Edit full benchmark JSON</summary><textarea id="benchmark-editor" spellCheck={false} aria-label="Benchmark JSON" value={draft.text} onChange={event => setDraft({ ...draft, text: event.target.value })} /></details>
      <button className="primary" disabled={busy} onClick={() => { void act(async () => { const result = await request<{ id: string }>('/datasets', json(parseDraft(draft.text))); setDraft({ ...draft, id: result.id }); await refreshDatasets(); setChoice(result.id); setLaunchId(result.id); setMessage('Saved. Select this version when launching.'); }); }}>Save benchmark version</button>
    </> : <p className="muted">Open an existing benchmark or import documents to begin.</p>}</div></Panel><div className="section-gap" /><Panel title="Background jobs" description="Latest 30 jobs · progress counts processed questions · page remains usable"><Jobs data={jobs} inspect={props.inspect} /></Panel></>;
}

const sampleRecords = [{ case_id: 'external-q1', question: 'What is the annual leave entitlement?', response: '24 days per calendar year. [leave-policy-1]', contexts: [{ id: 'leave-policy-1', text: 'Annual leave entitlement is 24 days per calendar year.', source: 'policy.md' }], reference: '24 days per calendar year.', relevant_ids: ['leave-policy-1'], slice: 'direct', latency_ms: 120 }];

function connectorCode(dataset: string, split: string, project: string) {
  return `import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = ${JSON.stringify(window.location.origin)}
DATASET_ID = ${JSON.stringify(dataset)}
SPLIT = ${JSON.stringify(split)}
PROJECT = ${JSON.stringify(project)}

def predict(question):
    # Replace with your pipeline. Return response and retrieved contexts with stable IDs.
    raise NotImplementedError("Connect your RAG pipeline here")

def api(method, path, payload=None):
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OBSERVATORY_API_KEY"]}
    body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    try:
        with urlopen(Request(BASE_URL + path, body, headers, method=method), timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Observatory HTTP {error.code}: {error.read().decode()}") from error

cases = api("GET", "/api/v1/datasets/" + DATASET_ID + "/questions?split=" + SPLIT)["cases"]
predictions = []
for case in cases:
    start = time.perf_counter()
    result = predict(case["question"])
    predictions.append({"case_id": case["id"], "response": result["response"], "contexts": result["contexts"],
                        "latency_ms": (time.perf_counter() - start) * 1000})
job = api("POST", "/api/v1/predictions", {"project": PROJECT, "dataset_id": DATASET_ID, "split": SPLIT,
          "predictions": predictions, "pipeline_config": {"version": "baseline"}, "ragas": False, "mlflow": False})
print("Accepted job:", job["id"])
print("Open Observatory > Integrations > Recent jobs to inspect results.")
`;
}

export function Integration(props: Props) {
  const jobs = useJobs();
  const [dataset, setDataset] = useState(props.draft?.id || props.datasets[0]?.id || ''), [split, setSplit] = useState('test'), [project, setProject] = useState('my-rag-corpus-v1');
  const [code, setCode] = useState(''), [notice, setNotice] = useState(''), [error, setError] = useState('');
  const [records, setRecords] = useState(JSON.stringify(sampleRecords, null, 2)), [busy, setBusy] = useState(false);
  function invalidate() { setCode(''); setNotice('Settings changed. Generate a new example.'); }
  async function generate() {
    setError(''); setCode('');
    try { if (!project.trim()) throw new Error('Enter a project / corpus version.'); const result = await request<{ cases: unknown[] }>(`/datasets/${encodeURIComponent(dataset)}/questions?split=${encodeURIComponent(split)}`); setCode(connectorCode(dataset, split, project.trim())); setNotice(`${result.cases.length} questions selected. Only IDs and questions are sent to your pipeline; evaluation labels stay in Observatory.`); }
    catch (reason) { setError(errorText(reason)); }
  }
  return <><Heading label="CONNECT YOUR PROJECT" title="Keep your pipeline. Evaluate its outputs." description="Use the Python client or JSON API with LangChain, LlamaIndex, custom Python, or any system that returns an answer and retrieved contexts." />
    <ErrorMessage message={error} />{notice && <p role="status" className="page-note">{notice}</p>}
    <Panel title="Connect through the API" description="Save labels once. Your project sends only its actual predictions."><div className="panel-body prose"><p>Save a labeled benchmark in Run experiments, using your own pipeline's chunk IDs. Choose it below and generate a Python HTTP example.</p><div className="form-grid"><label>Saved benchmark<select value={dataset} onChange={event => { setDataset(event.target.value); invalidate(); }}><DatasetOptions datasets={props.datasets} /></select></label><label>Question split<select value={split} onChange={event => { setSplit(event.target.value); invalidate(); }}><option>test</option><option>dev</option></select></label><label>Project / corpus version<input value={project} onChange={event => { setProject(event.target.value); invalidate(); }} /></label></div><button className="primary" disabled={!dataset} onClick={() => { void generate(); }}>Generate API example</button>{code && <><p>Replace <code>predict(question)</code> with your pipeline call. Return its answer and retrieved chunks in rank order, with stable IDs matching the labels.</p><button className="quiet" onClick={() => { void navigator.clipboard.writeText(code).then(() => setNotice('Python API example copied.')).catch(reason => setError(`Could not copy: ${errorText(reason)}. Select and copy the code manually.`)); }}>Copy Python code</button><pre>{code}</pre><p>A job ID means accepted, not passed; inspect the results after completion.</p></>}</div></Panel>
    <div className="notice">External evaluation · Your project runs retrieval and generation. Observatory evaluates the supplied outputs. Original internal spans are not reconstructed.</div>
    <div className="grid-2"><Panel title="Python integration" description="Install this project into your existing virtual environment using pip install -e PATH."><div className="panel-body prose"><pre>{`from observatory.client import ObservatoryClient

client = ObservatoryClient("http://127.0.0.1:8000")
job = client.evaluate(project="support-rag-v1", records=records,
                      pipeline_config={"retriever": "your-retriever"},
                      ragas=False, mlflow=False)
print(client.wait(job["id"]))`}</pre><p>Use <code>evaluate_pipeline(project, benchmark, pipeline)</code> to run a callback locally on labeled questions. The callback receives only the question and returns <code>{'{response, contexts}'}</code>.</p><p>Use an API key in <code>OBSERVATORY_API_KEY</code>. Use stable context IDs matching your gold labels. Supplied pipeline latency is retained separately from measured evaluation time.</p></div></Panel>
      <Panel title="Submit existing outputs" description="Paste a JSON array, or import JSON/JSONL exported by your application."><div className="panel-body"><form onSubmit={event => { event.preventDefault(); const data = new FormData(event.currentTarget); setError(''); setBusy(true); void (async () => { try { const job = await request<Job>('/evaluations', json({ project: data.get('project'), records: JSON.parse(records) as unknown, ragas: data.has('ragas'), mlflow: data.has('mlflow') })); setNotice(`Queued evaluation ${job.id.slice(0, 12)}.`); await jobs.load(); } catch (reason) { setError(errorText(reason)); } finally { setBusy(false); } })(); }}>
        <label>Project / corpus version<input name="project" defaultValue="my-existing-rag-v1" required /></label><label>Import saved records (optional)<input type="file" accept=".json,.jsonl" onChange={event => { const file = event.target.files?.[0]; if (!file) return; void file.text().then(text => { const value: unknown = text.trim().startsWith('[') ? JSON.parse(text) : text.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line) as unknown); setRecords(JSON.stringify(value, null, 2)); }).catch(reason => setError(errorText(reason))); }} /></label><label>Evaluation records<textarea id="external-records" spellCheck={false} required value={records} onChange={event => setRecords(event.target.value)} /></label><Integrations session={props.session} /><button className="primary" disabled={busy}>Evaluate supplied outputs →</button></form></div></Panel></div>
    <Panel title="Recent jobs" description="Completed evaluations appear in Experiments and Trace explorer."><Jobs data={jobs} inspect={props.inspect} /></Panel></>;
}
