import { useEffect, useRef, useState } from 'react';
import { checkResponse, json, remove, request } from './api';
import type { ApiKey, Chunk, Collection, Document } from './api';
import { EventStream } from './stream';
import { Heading, errorText } from './ui';

type Source = { number: number; citation: string; text: string };
type Message = {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  traceId?: string;
  error?: string;
};

function CollectionSelect({ collections, value, onChange, disabled = false, id }: {
  collections: Collection[]; value: string; onChange: (id: string) => void; disabled?: boolean; id?: string;
}) {
  return <select id={id} value={value} onChange={event => onChange(event.target.value)} disabled={disabled} aria-label="Collection">
    <option value="">Select a collection</option>
    {collections.map(collection => <option key={collection.id} value={collection.id}>{collection.name}</option>)}
  </select>;
}

export function Documents({ collections, reload }: { collections: Collection[]; reload: () => Promise<void> }) {
  const [selected, setSelected] = useState('');
  const [name, setName] = useState('');
  const [documents, setDocuments] = useState<Document[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [vision, setVision] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [chunks, setChunks] = useState<{ name: string; items: Chunk[] } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (selected && !collections.some(item => item.id === selected)) setSelected('');
  }, [collections, selected]);

  useEffect(() => {
    setDocuments([]);
    setChunks(null);
    if (!selected) return;
    let active = true;
    const load = async () => {
      try {
        const items = await request<Document[]>(`/collections/${encodeURIComponent(selected)}/documents`);
        if (active) setDocuments(items);
      } catch (reason) {
        if (active) setError(errorText(reason));
      }
    };
    void load();
    const timer = window.setInterval(() => { void load(); }, 5000);
    return () => { active = false; window.clearInterval(timer); };
  }, [selected]);

  async function action(run: () => Promise<void>) {
    setError('');
    setBusy(true);
    try { await run(); } catch (reason) { setError(errorText(reason)); } finally { setBusy(false); }
  }

  async function refreshDocuments(id = selected) {
    setDocuments(await request<Document[]>(`/collections/${encodeURIComponent(id)}/documents`));
  }

  return <>
    <Heading label="DOCUMENT WORKSPACE" title="Your sources, in one place." description="Create a collection, upload documents and inspect indexed passages." />
    <div className="notice"><span>Collections and documents are shared with all signed-in users. Anyone with an account can view or delete them.</span></div>
    {error && <p className="error-message" role="alert">{error}</p>}
    <div className="grid-2">
      <section className="panel"><div className="panel-head"><div><h2>Collections</h2><p>Choose the sources for a conversation.</p></div></div>
        <div className="panel-body">
          <form onSubmit={event => { event.preventDefault(); void action(async () => {
            const created = await request<Collection>('/collections', json({ name: name.trim() }));
            setName(''); await reload(); setSelected(created.id);
          }); }}>
            <label htmlFor="collection-name">New collection</label>
            <div className="filters"><input id="collection-name" value={name} onChange={event => setName(event.target.value)} maxLength={120} required placeholder="e.g. Product documentation" /><button className="primary" disabled={busy || !name.trim()}>Create</button></div>
          </form>
          <label htmlFor="collections-select">Selected collection</label>
          <div className="filters"><CollectionSelect id="collections-select" collections={collections} value={selected} onChange={setSelected} disabled={busy} />
            <button type="button" className="quiet" disabled={!selected || busy} onClick={() => {
              const collection = collections.find(item => item.id === selected);
              if (!collection || !window.confirm(`Delete "${collection.name}" and all its documents for everyone?`)) return;
              void action(async () => { await remove(`/collections/${encodeURIComponent(selected)}`); setSelected(''); await reload(); });
            }}>Delete collection</button></div>
        </div>
      </section>
      <section className="panel"><div className="panel-head"><div><h2>Upload a document</h2><p>Files are indexed by the background worker.</p></div></div>
        <div className="panel-body"><form onSubmit={event => { event.preventDefault(); if (!file || !selected) return; void action(async () => {
          const data = new FormData(); data.append('file', file); data.append('vision', String(vision));
          await request<Document>(`/collections/${encodeURIComponent(selected)}/documents`, { method: 'POST', body: data });
          setFile(null); if (fileRef.current) fileRef.current.value = ''; await refreshDocuments(); await reload();
        }); }}>
          <label htmlFor="document-file">File</label><input ref={fileRef} id="document-file" type="file" onChange={event => setFile(event.target.files?.[0] ?? null)} required />
          <label className="modern-check"><input type="checkbox" checked={vision} onChange={event => setVision(event.target.checked)} /> Describe diagrams and tables (slower)</label>
          <button className="primary" disabled={busy || !selected || !file}>Upload and index</button>
          <p className="page-note">Up to 30 MiB per file. PDF scanning and diagram analysis may take time.</p>
        </form></div>
      </section>
    </div>
    <section className="panel"><div className="panel-head"><div><h2>Documents</h2><p>Status refreshes automatically while this page is open.</p></div></div>
      <div className="panel-body">{!selected ? <p className="muted">Select a collection to see its documents.</p> : documents.length === 0 ? <p className="muted">No documents in this collection.</p> :
        <div className="table-scroll"><table><thead><tr><th>Document</th><th>Status</th><th>Chunks</th><th>Actions</th></tr></thead><tbody>
          {documents.map(document => <tr key={document.id}><td>{document.name}{document.error && <div className="error-message">{document.error}</div>}</td><td>{document.status}</td><td>{document.chunks}</td><td>
            <button className="link" disabled={busy || document.status !== 'READY'} onClick={() => { void action(async () => {
              const items = await request<Chunk[]>(`/documents/${encodeURIComponent(document.id)}/chunks?limit=100`);
              setChunks({ name: document.name, items });
            }); }}>Inspect chunks</button>{' · '}
            <button className="link" disabled={busy} onClick={() => {
              if (!window.confirm(`Delete "${document.name}" for everyone?`)) return;
              void action(async () => { await remove(`/documents/${encodeURIComponent(document.id)}`); setChunks(null); await refreshDocuments(); await reload(); });
            }}>Delete</button></td></tr>)}</tbody></table></div>}
      </div>
    </section>
    {chunks && <section className="panel"><div className="panel-head"><div><h2>Indexed passages: {chunks.name}</h2><p>First 100 chunks.</p></div><button className="quiet" onClick={() => setChunks(null)}>Close</button></div>
      <div className="panel-body">{chunks.items.map(chunk => <div className="evidence" key={chunk.id}><strong>{chunk.citation}</strong><p>{chunk.text}</p></div>)}</div></section>}
  </>;
}

export function Chat({ collections }: { collections: Collection[] }) {
  const [selected, setSelected] = useState('');
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [working, setWorking] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  async function ask() {
    const text = question.trim();
    if (!text || !selected || working) return;
    const history = messages.flatMap((message, index) => {
      const previous = messages[index - 1];
      if (message.role === 'assistant' && !message.error && previous?.role === 'user') {
        return [previous, message].map(({ role, content }) => ({ role, content: content.slice(0, 20000) }));
      }
      return [];
    }).slice(-20);
    setMessages(previous => [...previous, { role: 'user', content: text }, { role: 'assistant', content: '' }]);
    setQuestion(''); setWorking(true);
    const abort = new AbortController(); controller.current = abort;
    let answer = '', sources: Source[] = [], traceId = '', completed = false;
    const update = (error?: string) => setMessages(previous => [
      ...previous.slice(0, -1), { role: 'assistant', content: answer, sources, traceId, error },
    ]);
    try {
      const response = await fetch(`/api/v1/collections/${encodeURIComponent(selected)}/chat`, {
        ...json({ question: text, history, top_k: 5 }), signal: abort.signal,
      });
      await checkResponse(response);
      if (!response.body) throw new Error('The server did not return an answer stream.');
      const reader = response.body.getReader(), decoder = new TextDecoder(), stream = new EventStream();
      while (true) {
        const part = await reader.read();
        const events = stream.push(decoder.decode(part.value, { stream: !part.done }));
        for (const event of events) {
          if (event.event === 'sources') sources = event.data as Source[];
          if (event.event === 'token') answer += (event.data as { text: string }).text;
          if (event.event === 'error') throw new Error((event.data as { error: string }).error);
          if (event.event === 'done') { completed = true; traceId = (event.data as { trace_id: string }).trace_id; }
          update();
        }
        if (part.done) break;
      }
      stream.finish();
      if (!completed) throw new Error('The answer stream ended before completion.');
    } catch (reason) {
      if (!abort.signal.aborted) update(errorText(reason));
    } finally {
      if (!abort.signal.aborted) setWorking(false);
      controller.current = null;
    }
  }

  return <>
    <Heading label="DOCUMENT CHAT" title="Ask your documents." description="Answers stream from your selected collection and are recorded as application traces." />
    <div className="notice"><span>Collections are shared by all accounts. Chat history stays on this page and is cleared when you leave it; traces follow your account's visibility rules.</span></div>
    <div className="filters"><CollectionSelect collections={collections} value={selected} disabled={working} onChange={id => { setSelected(id); setMessages([]); }} />
      <button className="quiet" disabled={working || messages.length === 0} onClick={() => setMessages([])}>Clear conversation</button></div>
    <div className="chat-messages" aria-live="polite">
      {messages.length === 0 && <div className="empty"><h2>Start with a question.</h2><p>Choose a collection containing ready documents and ask about its contents.</p></div>}
      {messages.map((message, index) => <article className={`chat-message ${message.role}`} key={index}><strong>{message.role === 'user' ? 'You' : 'Assistant'}</strong>
        <p>{message.content || (working && index === messages.length - 1 ? 'Waiting for an answer…' : '')}</p>
        {message.error && <p className="error-message" role="alert">{message.error}</p>}
        {!!message.sources?.length && <details><summary>Retrieved sources ({message.sources.length})</summary>{message.sources.map(source => <div className="evidence" key={source.number}><strong>[{source.number}] {source.citation}</strong><p>{source.text}</p></div>)}</details>}
        {message.traceId && <p className="page-note">Trace ID: {message.traceId}</p>}</article>)}
    </div>
    <form className="chat-compose" onSubmit={event => { event.preventDefault(); void ask(); }}>
      <label htmlFor="chat-question">Your question</label>
      <textarea id="chat-question" value={question} onChange={event => setQuestion(event.target.value)} maxLength={4000} rows={3} placeholder="Ask a question about your documents…" required />
      <button className="primary" disabled={!selected || working || !question.trim()}>{working ? 'Answering…' : 'Send question'}</button>
    </form>
  </>;
}

export function Settings() {
  const [keys, setKeys] = useState<ApiKey[]>([]);
  const [name, setName] = useState('');
  const [newKey, setNewKey] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const load = () => request<ApiKey[]>('/api-keys').then(setKeys);
  useEffect(() => { void load().catch(reason => setError(errorText(reason))); }, []);
  async function action(run: () => Promise<void>) {
    setError(''); setBusy(true);
    try { await run(); } catch (reason) { setError(errorText(reason)); } finally { setBusy(false); }
  }
  return <>
    <Heading label="ACCOUNT" title="API access." description="Manage the keys used by your notebooks and applications." />
    {error && <p className="error-message" role="alert">{error}</p>}
    <section className="panel"><div className="panel-head"><div><h2>API keys</h2><p>Keys inherit your account's trace visibility. Keep them private.</p></div></div>
      <div className="panel-body">
        <form onSubmit={event => { event.preventDefault(); void action(async () => {
          const key = await request<{ key: string }>('/api-keys', json({ name: name.trim() }));
          setNewKey(key.key); setName(''); await load();
        }); }}><label htmlFor="key-name">Key name</label><div className="filters"><input id="key-name" value={name} onChange={event => setName(event.target.value)} maxLength={120} placeholder="e.g. notebook" required /><button className="primary" disabled={busy || !name.trim()}>Create key</button></div></form>
        {newKey && <div className="notice"><div><strong>Copy this key now; it will not be shown again.</strong><pre>{newKey}</pre><button className="link" onClick={() => setNewKey('')}>Dismiss</button></div></div>}
        {keys.length ? <div className="table-scroll"><table><thead><tr><th>Name</th><th>Created</th><th></th></tr></thead><tbody>{keys.map(key => <tr key={key.id}><td>{key.name}</td><td>{new Date(key.created_at).toLocaleString()}</td><td><button className="link" disabled={busy} onClick={() => {
          if (!window.confirm(`Revoke "${key.name}"? Applications using it will no longer authenticate.`)) return;
          void action(async () => { await remove(`/api-keys/${encodeURIComponent(key.id)}`); await load(); });
        }}>Revoke</button></td></tr>)}</tbody></table></div> : <p className="muted">No API keys yet.</p>}
      </div>
    </section>
  </>;
}

