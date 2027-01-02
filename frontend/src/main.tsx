import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { HttpError, json, postEmpty, remove, request } from './api';
import type { Collection } from './api';
import { Chat, Documents, Settings } from './document-views';
import { ExperimentViews } from './experiments';
import { ApplicationTraces, Live } from './telemetry';
import { ErrorMessage, Heading, errorText } from './ui';
import { Integration, Workbench } from './workflows';
import type { Draft } from './workflows';
import type { Dataset, Run, Session, TraceFilter } from './types';

const navigation = [
  ['overview', '◫', 'Overview'], ['live', '◉', 'Live overview'], ['apptraces', '⌁', 'Application traces'],
  ['chat', '◇', 'Document chat'], ['documents', '▤', 'Documents'], ['workbench', '＋', 'Run experiments'],
  ['integration', '⇄', 'Integrations'], ['experiments', '⚗', 'Experiments'], ['traces', '⌁', 'Trace explorer'],
  ['evaluation', '▦', 'Evaluation'], ['drift', '≋', 'Distribution shift'], ['methodology', '◎', 'Methodology'],
  ['settings', '⚙', 'Settings'],
] as const;
type View = typeof navigation[number][0];
type ExperimentView = 'overview' | 'experiments' | 'traces' | 'evaluation' | 'drift' | 'methodology';

function currentView(): View {
  const value = window.location.hash.slice(1).replace(/^\/+/, '');
  return navigation.find(item => item[0] === value)?.[0] ?? 'overview';
}

function isExperimentView(view: View): view is ExperimentView {
  return view === 'overview' || view === 'experiments' || view === 'traces' || view === 'evaluation' || view === 'drift' || view === 'methodology';
}

function Login({ signedIn }: { signedIn: () => Promise<void> }) {
  const [signup, setSignup] = useState(false), [email, setEmail] = useState(''), [password, setPassword] = useState(''), [confirm, setConfirm] = useState('');
  const [error, setError] = useState(''), [message, setMessage] = useState(''), [busy, setBusy] = useState(false);
  async function submit() {
    setError(''); setMessage(''); setBusy(true);
    try {
      if (signup) {
        if (password !== confirm) throw new Error('Passwords do not match.');
        await request<null>('/accounts', json({ email, password }));
        setSignup(false); setPassword(''); setConfirm(''); setMessage('Account created. Sign in with your new password.');
      } else {
        await postEmpty('/session', { email, password });
        await signedIn();
      }
    } catch (reason) { setError(errorText(reason)); } finally { setBusy(false); }
  }
  return <><Heading label={signup ? 'SIGN UP' : 'SIGN IN'} title={signup ? 'Create an account.' : 'Welcome back.'} description={signup ? 'Collections, datasets, experiments and jobs are shared with other accounts.' : 'Use your team account.'} />
    <form onSubmit={event => { event.preventDefault(); void submit(); }}><label>Email<input type="email" autoComplete="username" value={email} onChange={event => setEmail(event.target.value)} maxLength={254} required /></label><label>{signup ? 'Password (at least 12 characters)' : 'Password'}<input type="password" autoComplete={signup ? 'new-password' : 'current-password'} value={password} onChange={event => setPassword(event.target.value)} minLength={signup ? 12 : undefined} maxLength={1000} required /></label>
      {signup && <label>Confirm password<input type="password" autoComplete="new-password" value={confirm} onChange={event => setConfirm(event.target.value)} required /></label>}<button className="primary" disabled={busy}>{signup ? 'Create account' : 'Sign in'}</button></form>
    <ErrorMessage message={error} />{message && <p role="status">{message}</p>}<p>{signup ? 'Already have an account? ' : 'New here? '}<button className="link" onClick={() => { setSignup(!signup); setError(''); setMessage(''); }}>{signup ? 'Sign in' : 'Create an account'}</button></p></>;
}

function App() {
  const [view, setView] = useState<View>(currentView), [session, setSession] = useState<Session | null>(null);
  const [runs, setRuns] = useState<Run[]>([]), [datasets, setDatasets] = useState<Dataset[]>([]), [selected, setSelected] = useState('');
  const [collections, setCollections] = useState<Collection[]>([]), [draft, setDraft] = useState<Draft | null>(null);
  const [filter, setFilter] = useState<TraceFilter>({}), [loading, setLoading] = useState(true), [error, setError] = useState('');
  const sessionGeneration = useRef(0);

  function clearSession() {
    sessionGeneration.current += 1;
    setSession(null); setRuns([]); setDatasets([]); setSelected(''); setCollections([]); setDraft(null); setFilter({});
  }
  async function refresh() {
    const generation = sessionGeneration.current;
    setError('');
    try {
      const current = await request<Session>('/session');
      const [nextRuns, nextDatasets] = await Promise.all([request<Run[]>('/runs'), request<Dataset[]>('/datasets')]);
      if (generation !== sessionGeneration.current) return;
      setSession(current); setRuns(nextRuns); setDatasets(nextDatasets);
      setSelected(id => nextRuns.some(run => run.id === id) ? id : nextRuns[0]?.id ?? '');
    } catch (reason) {
      if (generation !== sessionGeneration.current) return;
      if (reason instanceof HttpError && reason.status === 401) clearSession();
      else setError(errorText(reason));
    } finally { if (generation === sessionGeneration.current) setLoading(false); }
  }
  useEffect(() => {
    const expired = () => { clearSession(); setLoading(false); };
    const changed = () => { setView(currentView()); setFilter({}); };
    window.addEventListener('observatory:session-expired', expired);
    window.addEventListener('hashchange', changed);
    void refresh();
    return () => { window.removeEventListener('observatory:session-expired', expired); window.removeEventListener('hashchange', changed); };
  }, []);

  async function reloadCollections() { setCollections(await request<Collection[]>('/collections')); }
  useEffect(() => {
    if (!session || (view !== 'documents' && view !== 'chat')) return;
    let active = true;
    void request<Collection[]>('/collections').then(items => { if (active) setCollections(items); }).catch(reason => { if (active) setError(errorText(reason)); });
    return () => { active = false; };
  }, [session, view]);

  function navigate(next: View, nextFilter: TraceFilter = {}) {
    setError(''); setFilter(nextFilter); setView(next);
    const hash = `#/${next}`;
    if (window.location.hash !== hash) {
      window.history.pushState(null, '', hash);
    }
    window.scrollTo(0, 0);
  }
  async function inspect(id: string) {
    const nextRuns = await request<Run[]>('/runs');
    setRuns(nextRuns); setSelected(id); navigate('traces');
  }
  async function signOut() {
    try { await remove('/session'); clearSession(); }
    catch (reason) { setError(errorText(reason)); }
  }
  const title = navigation.find(item => item[0] === view)?.[2] ?? 'Overview';
  const content = !session ? <Login signedIn={refresh} /> : view === 'live' ? <Live admin={session.admin} open={next => navigate('apptraces', next)} /> :
    view === 'apptraces' ? <ApplicationTraces key={JSON.stringify(filter)} admin={session.admin} filter={filter} reset={() => setFilter({})} /> :
    view === 'documents' ? <Documents collections={collections} reload={reloadCollections} /> :
    view === 'chat' ? <Chat collections={collections} /> : view === 'settings' ? <Settings /> :
    view === 'workbench' || view === 'integration' ? (() => {
      const props = { session, datasets, draft, setDraft, refreshDatasets: async () => setDatasets(await request<Dataset[]>('/datasets')), inspect };
      return view === 'workbench' ? <Workbench {...props} /> : <Integration {...props} />;
    })() :
    isExperimentView(view) ? <ExperimentViews view={view} runs={runs} selected={selected} select={setSelected} inspect={id => { setSelected(id); navigate('traces'); }} showExperiments={() => navigate('experiments')} /> : null;

  return <><aside><a className="brand" href="#/overview" aria-label="RAG Observatory home"><span className="logo">◈</span> observatory<span className="dot">.</span></a><div className="workspace"><span className="workspace-icon">R</span><div>RAG Observatory<small>Shared workspace</small></div></div><div className="nav-label">WORKSPACE</div>
    <nav>{navigation.map(([id, icon, name]) => <button key={id} disabled={!session} aria-current={view === id ? 'page' : undefined} className={view === id ? 'active' : ''} onClick={() => navigate(id)}><span>{icon}</span> {name}</button>)}</nav>
    <div className="sidebar-bottom"><span className="status-dot" /> Local telemetry store<small>{session ? `${session.email}${session.admin ? ' · Admin' : ''}` : 'Sign in to continue.'}</small><div className="avatar">{session?.email.slice(0, 1).toUpperCase() || 'R'}</div><span>Observability workspace</span></div></aside>
    <div className="shell"><header><div>Workspace <span>/</span> <strong>{title}</strong></div><div className="header-right"><span className="pill">● Local</span>{session && <><button className="quiet" onClick={() => { void signOut(); }}>Sign out</button><button className="quiet" onClick={() => { void refresh(); }}>↻ Refresh</button></>}</div></header>
      <main aria-live="polite"><ErrorMessage message={error} />{loading ? <p>Loading workspace…</p> : content}</main><footer>RAG Observatory <span>Reproducible experiments. Inspectable evidence.</span><span>MLflow / RAGAS / Python</span></footer></div></>;
}

const root = document.getElementById('root');
if (!root) throw new Error('Missing application root.');
createRoot(root).render(<App />);
