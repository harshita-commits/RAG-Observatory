/* Local assets only. Every number below comes from the persisted experiment API. */
const $ = s => document.querySelector(s);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
}[c]));
const fmt = (v, digits = 3) => (v == null ? '—' : Number(v).toFixed(digits));
const pct = v => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
const avg = (r, k) => r?.summary?.[k]?.mean ?? null;

let traceFilter = {}, liveDays = 7;
let runs = [], traces = [], selected = '', view = 'overview';
let datasets = [], session = null, draft = null, draftId = '', jobTimer = null;

async function api(path, options) {
  const response = await fetch(path, options);
  const data = response.status === 204 ? null : await response.json();
  if (!response.ok) throw Object.assign(Error(data.error || 'Request failed'), { status: response.status });
  return data;
}

function post(path, data) {
  return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
}

function showSignIn() {
  session = null;
  $('#main').innerHTML = `${title('SIGN IN', 'Welcome back.', 'Use your team account.')}<form id="sign-in"><label for="email">Email</label><input id="email" type="email" autocomplete="username" required><label for="password">Password</label><input id="password" type="password" autocomplete="current-password" required><button class="primary" type="submit">Sign in</button></form><div id="sign-in-message" role="alert"></div><p>New here? <button id="show-sign-up" class="link" type="button">Create an account</button></p>`;
  $('#show-sign-up').onclick = showSignUp;
  $('#sign-in').onsubmit = async e => {
    e.preventDefault();
    try {
      await post('/api/v1/session', { email: $('#email').value, password: $('#password').value });
    } catch (err) {
      message('#sign-in-message', err.message, true);
      return;
    }
    refresh().catch(showError);
  };
}

function showSignUp() {
  $('#main').innerHTML = `${title('SIGN UP', 'Create an account.', 'Collections, datasets, experiments and jobs are shared with other accounts.')}<form id="sign-up"><label for="email">Email</label><input id="email" type="email" maxlength="254" autocomplete="username" required><label for="password">Password (at least 12 characters)</label><input id="password" type="password" minlength="12" maxlength="1000" autocomplete="new-password" required><label for="confirm-password">Confirm password</label><input id="confirm-password" type="password" autocomplete="new-password" required><button class="primary" type="submit">Create account</button></form><div id="sign-up-message" role="alert"></div><p>Already have an account? <button id="show-sign-in" class="link" type="button">Sign in</button></p>`;
  $('#show-sign-in').onclick = showSignIn;
  $('#sign-up').onsubmit = async e => {
    e.preventDefault();
    if ($('#password').value !== $('#confirm-password').value) {
      message('#sign-up-message', 'Passwords do not match.', true);
      return;
    }
    const email = $('#email').value;
    try {
      await post('/api/v1/accounts', { email, password: $('#password').value });
    } catch (err) {
      message('#sign-up-message', err.message, true);
      return;
    }
    showSignIn();
    $('#email').value = email;
    message('#sign-in-message', 'Account created. Sign in with your new password.');
  };
}

async function createApiKey() {
  const name = prompt('Name this API key, for example "notebook"');
  if (!name) return;
  const { key } = await post('/api/v1/api-keys', { name });
  prompt('Copy the key now. It is not shown again.', key);
}

function title(kicker, heading, subtitle, action = '') {
  return `<div class="title-row"><div><div class="eyebrow">${esc(kicker)}</div><h1>${esc(heading)}</h1><p class="subtitle">${esc(subtitle)}</p></div>${action}</div>`;
}

function badge(text, type = '') {
  return `<span class="badge ${type}">${esc(text)}</span>`;
}

function label(r) {
  if (r.config.mode === 'external') {
    return `${r.dataset?.name ?? 'External project'} / supplied outputs · ${r.config.ragas ? 'RAGAS' : 'offline diagnostics'}`;
  }
  return `${r.dataset?.name ?? 'Bundled SaaS'} / ${r.config.strategy.toUpperCase()} · k=${r.config.top_k} · ${r.config.split} · ${r.config.mode}${r.config.ragas ? ' · RAGAS' : ''}`;
}

function runPicker() {
  const options = runs.map(
    r => `<option value="${esc(r.id)}" ${r.id === selected ? 'selected' : ''}>${esc(label(r))} · ${esc(r.id.slice(0, 6))}</option>`,
  ).join('');
  return `<label class="filter-label" for="run-select">Inspect experiment</label> <select id="run-select" class="run-select">${options}</select>`;
}

function selectedRun() {
  return runs.find(r => r.id === selected) || runs[0];
}

function metric(name, value, note, unit = '', good = false, extra = '') {
  return `<div class="metric"><div class="label">${esc(name)}<span>↗</span></div><div class="value">${esc(value)}<span class="unit">${esc(unit)}</span></div><div class="note ${good ? 'good' : ''}">${esc(note)}</div>${extra}</div>`;
}

function panel(heading, sub, body, extra = '') {
  return `<section class="panel"><div class="panel-head"><div><h2>${esc(heading)}</h2><p>${esc(sub)}</p></div>${extra}</div>${body}</section>`;
}

function empty() {
  return `<div class="empty"><h2>Your first experiment starts here.</h2><p>Choose Run experiments in the sidebar to launch a built-in benchmark or import your own documents.</p></div>`;
}

function chart(experiments) {
  const w = 570, h = 230, left = 42, right = 20, top = 20, bottom = 47;
  const iw = w - left - right, ih = h - top - bottom;
  const y = v => top + (1 - v) * ih;
  let svg = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Mean retrieval recall and 95 percent bootstrap confidence intervals by experiment">`;
  [0, 0.25, 0.5, 0.75, 1].forEach(v => {
    svg += `<line class="axis" x1="${left}" x2="${w - right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 10}" y="${y(v) + 3}" text-anchor="end">${v.toFixed(2)}</text>`;
  });
  experiments.forEach((r, i) => {
    const x = left + iw * (i + 0.5) / experiments.length;
    const m = r.summary.recall_at_k;
    if (!m) return;
    svg += `<rect x="${x - 17}" y="${y(m.mean)}" width="34" height="${ih * m.mean}" fill="${r.id === selected ? '#2e8975' : '#b6d5c6'}" rx="3"/>`;
    svg += `<line x1="${x}" x2="${x}" y1="${y(m.low)}" y2="${y(m.high)}" stroke="#264b42"/>`;
    svg += `<path d="M${x - 5},${y(m.low)}h10 M${x - 5},${y(m.high)}h10" stroke="#264b42"/>`;
    svg += `<text x="${x}" y="${h - 27}" text-anchor="middle">${esc(r.config.strategy.toUpperCase())}</text>`;
    svg += `<text x="${x}" y="${h - 12}" text-anchor="middle">k=${esc(r.config.top_k)}</text>`;
  });
  return svg + '</svg>';
}

function runsTable(items) {
  const rows = items.map(r => {
    const passed = Object.values(r.gates).filter(g => g.passed).length;
    const total = Object.keys(r.gates).length;
    return `<tr><td><div class="name">${esc(label(r))}</div><div class="mono">${esc(r.id.slice(0, 12))}</div></td><td>${fmt(avg(r, 'recall_at_k'))}</td><td>${fmt(avg(r, 'mrr'))}</td><td>${fmt(avg(r, 'ndcg'))}</td><td>${fmt(r.summary.latency_p95_ms, 2)} ms</td><td>${badge(`${passed} / ${total} passed`, passed === total ? '' : 'warn')}</td><td><button class="link inspect-run" data-id="${esc(r.id)}">Inspect ↗</button></td></tr>`;
  }).join('');
  return `<div class="table-scroll"><table><thead><tr><th>Experiment / run ID</th><th>Recall @ k</th><th>MRR</th><th>nDCG</th><th>p95 latency</th><th>Quality gates</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function overview() {
  const r = selectedRun();
  const isExternal = r.config.mode === 'external';
  const cohort = runs
    .filter(x => x.dataset_sha256 === r.dataset_sha256 && x.config.split === r.config.split && x.config.mode === r.config.mode && x.config.ragas === r.config.ragas)
    .slice(0, 9)
    .reverse();
  const modeSummary = isExternal
    ? 'External pipeline evaluation · Supplied answers and contexts. Retrieval and generation remain in your project.'
    : `<strong>${r.config.mode === 'offline' ? 'Offline research mode' : 'Live provider mode'}</strong> · ${r.config.mode === 'offline' ? 'Extractive answers. Lexical proxies are separate from RAGAS judge metrics.' : 'Provider-backed generation. Judge requests are enabled only when RAGAS is selected.'}`;
  const latencyLabel = isExternal ? 'EVALUATION LATENCY · P95' : 'REQUEST LATENCY · P95';
  const latencyNote = isExternal ? 'Measured evaluation time only; excludes your pipeline' : 'Measured wall time · includes evaluator';
  const slicesHtml = Object.entries(r.slices).map(
    ([s, v]) => `<div class="bar-row"><span>${esc(s)}</span><div class="track"><div class="fill" style="width:${100 * (v.recall_at_k?.mean ?? 0)}%"></div></div><span class="mono">${fmt(v.recall_at_k?.mean, 2)}</span></div>`,
  ).join('');

  return title(
    'EVALUATION WORKSPACE',
    'Understand every answer.',
    'Measure retrieval quality, compare experiments, and follow the evidence through your RAG pipeline.',
    `<button class="primary" id="go-experiments">Explore experiments ↗</button>`,
  )
    + `<div class="notice"><span>${modeSummary}</span><span>${runs.length} experiments recorded</span></div>`
    + `<div class="filters">${runPicker()}</div>`
    + `<div class="metrics">${metric('RETRIEVAL RECALL @ K', fmt(avg(r, 'recall_at_k')), `95% CI ${fmt(r.summary.recall_at_k?.low)} – ${fmt(r.summary.recall_at_k?.high)}`, '', true)}${metric('MEAN RECIPROCAL RANK', fmt(avg(r, 'mrr')), 'First relevant document rank')}${metric(latencyLabel, fmt(r.summary.latency_p95_ms, 2), latencyNote, ' ms')}${metric('RAGAS FAITHFULNESS', fmt(avg(r, 'ragas_faithfulness')), r.config.ragas ? 'LLM judge · answerable cases' : 'Not evaluated · enable live RAGAS')}</div>`
    + `<div class="grid-2">${panel('Retrieval performance', 'Same split and evaluation mode · mean with 95% bootstrap CI', `<div class="panel-body">${chart(cohort)}</div>`, badge(r.config.split, 'neutral'))}${panel('Quality by query type', 'Recall on answerable cases · selected experiment', `<div class="panel-body">${slicesHtml}<p class="page-note">Unanswerable queries use abstention accuracy: ${pct(avg(r, 'abstention_accuracy'))}. Slice sizes are small.</p></div>`)}</div>`
    + panel('Experiment ledger', 'Versioned configurations, measured outcomes, and explicit release gates', runsTable(runs.slice(0, 5)), `<button class="link" id="all-experiments">View all →</button>`)
    + `<p class="page-note">Confidence intervals reflect this question set; they do not establish production performance.</p>`;
}

function experiments() {
  const baselineOptions = runs.map(r => `<option value="${esc(r.id)}">${esc(label(r))} / ${esc(r.id.slice(0, 6))}</option>`).join('');
  const candidateOptions = runs.map((r, i) => `<option value="${esc(r.id)}" ${i === 1 ? 'selected' : ''}>${esc(label(r))} / ${esc(r.id.slice(0, 6))}</option>`).join('');
  return title(
    'EXPERIMENT TRACKING',
    'Evidence over intuition.',
    'Compare retrieval strategies with a paired bootstrap. Select a configuration on dev, then evaluate it once on test.',
  )
    + panel('Experiment ledger', 'Runs are persisted locally. MLflow-enabled runs also publish parameters, artifacts, metrics and traces.', runsTable(runs))
    + `<div class="section-gap"></div>`
    + panel(
      'Paired comparison',
      'Candidate minus baseline · retrieval recall @ k',
      `<div class="panel-body"><div class="filters"><label class="filter-label" for="baseline">Baseline</label><select id="baseline">${baselineOptions}</select><label class="filter-label" for="candidate">Candidate</label><select id="candidate">${candidateOptions}</select><button class="primary" id="compare">Compare runs</button></div><div id="comparison-result"></div></div>`,
    );
}

function traceTable(items, isExternal = selectedRun()?.config.mode === 'external') {
  const durationHeader = isExternal ? 'Evaluation duration' : 'Duration';
  const rows = items.map(t => {
    const signals = t.status === 'ERROR'
      ? badge(t.error_type, 'error')
      : (t.flags.length ? t.flags.map(f => badge(f.replaceAll('_', ' '), 'warn')).join(' ') : badge('No flags'));
    return `<tr><td style="max-width:350px;white-space:normal"><div class="name">${esc(t.question)}</div><span class="mono">${esc(t.case_id)} / ${esc(t.trace_id.slice(0, 10))}</span></td><td>${badge(t.slice, 'neutral')}</td><td>${fmt(t.metrics.recall_at_k)}</td><td>${fmt(t.latency_ms, 2)} ms</td><td>${signals}</td><td><button class="link open-trace" data-id="${esc(t.trace_id)}">Inspect →</button></td></tr>`;
  }).join('') || '<tr><td colspan="6">No matching requests.</td></tr>';
  return `<div class="table-scroll"><table><thead><tr><th>Request</th><th>Slice</th><th>Recall @ k</th><th>${durationHeader}</th><th>Signals</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function traceView() {
  const isExternal = selectedRun()?.config.mode === 'external';
  const subtitle = isExternal
    ? `${traces.length} evaluation records · displayed durations measure evaluation only; original pipeline timings are caller-reported separately`
    : `${traces.length} requests · select a row to inspect the complete request`;
  return title('REQUEST TELEMETRY', 'Follow the evidence.', 'Inspect retrieval, generation, guardrail signals, evaluator scores, and their connected span tree.')
    + `<div class="filters">${runPicker()}<input id="trace-search" placeholder="Search questions or request IDs" aria-label="Search questions or request IDs"><select id="trace-filter" aria-label="Filter requests"><option value="all">All requests</option><option value="flagged">Flagged only</option><option value="error">Errors only</option></select></div>`
    + panel('Trace explorer', subtitle, `<div id="trace-table">${traceTable(traces, isExternal)}</div>`);
}

const traceLink = (filter, text = 'View traces →') => `<button class="link view-traces" data-filter="${esc(JSON.stringify(filter))}">${esc(text)}</button>`;
const seconds = ms => (ms == null ? '—' : fmt(ms / 1000, 1));
const timed = ms => (ms == null ? '—' : `${seconds(ms)} s`);
const slowest = ms => (ms == null ? 'Not recorded in this period' : `Slowest 5% take over ${timed(ms)}`);
const share = (part, whole) => (whole ? `${(part * 100 / whole).toFixed(0)}` : '—');
const STOPPED = ['GeneratorExit', 'KeyboardInterrupt', 'CancelledError'];
const SIGNALS = { uncited: 'Answers without sources', unknown: '"I don\'t know" answers', cut_off: 'Cut-off answers' };

function dailyChart(days, series, name, format, stacked = false) {
  const w = 570, h = 200, left = 52, top = 14, bottom = 26, ih = h - top - bottom;
  const slot = (w - left - 10) / days.length;
  const width = Math.min(stacked ? slot * 0.7 : slot * 0.8 / series.length, 34);
  const total = d => (stacked ? series.reduce((sum, s) => sum + (s.value(d) || 0), 0) : Math.max(...series.map(s => s.value(d) || 0)));
  const max = Math.max(...days.map(total)) || 1;
  const y = v => top + (1 - v / max) * ih;
  let svg = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(name)}">`;
  [0, 0.5, 1].forEach(f => {
    svg += `<line class="axis" x1="${left}" x2="${w - 10}" y1="${y(f * max)}" y2="${y(f * max)}"/><text x="${left - 8}" y="${y(f * max) + 3}" text-anchor="end">${esc(format(f * max))}</text>`;
  });
  days.forEach((d, i) => {
    const middle = left + slot * (i + 0.5);
    let base = 0;
    series.forEach((s, n) => {
      const v = s.value(d) || 0;
      const x = stacked ? middle - width / 2 : middle + (n - series.length / 2) * width;
      if (v) svg += `<rect x="${x}" y="${y(base + v)}" width="${width * 0.92}" height="${ih * v / max}" fill="${s.color}" rx="2"><title>${esc(`${d.key} · ${s.name}: ${format(v)}`)}</title></rect>`;
      if (stacked) base += v;
    });
    if (i % Math.ceil(days.length / 8) === 0) svg += `<text x="${middle}" y="${h - 8}" text-anchor="middle">${esc(d.key.slice(5))}</text>`;
  });
  const legend = series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('');
  return `${svg}</svg><div class="legend">${legend}</div>`;
}

function groupTable(heading, groups, filter) {
  const rows = groups.map(
    g => `<tr><td class="name">${esc(g.key)}</td><td>${g.requests}</td><td>${share(g.errors, g.requests)}%</td><td>${timed(g.duration_p50_ms)}</td><td>${timed(g.ttft_p50_ms)}</td><td>${g.token_requests ? (g.input_tokens + g.output_tokens).toLocaleString() : '—'}</td><td>${traceLink(filter(g))}</td></tr>`,
  ).join('');
  return `<div class="table-scroll"><table><thead><tr><th>${esc(heading)}</th><th>Requests</th><th>Errors</th><th>Typical time</th><th>Typical TTFT</th><th>Tokens</th><th></th></tr></thead><tbody>${rows || '<tr><td colspan="7">Nothing recorded in this period.</td></tr>'}</tbody></table></div>`;
}

async function liveView() {
  const m = await api(`/api/v1/application-metrics?days=${liveDays}&utc_offset=${-new Date().getTimezoneOffset()}`);
  const t = m.total, since = m.since;
  const recorded = Object.fromEntries(m.days.map(d => [d.key, d]));
  const days = Array.from({ length: liveDays }, (_, i) => {
    const key = new Date(Date.parse(m.first_day) + i * 86400000).toISOString().slice(0, 10);
    return recorded[key] || { key };
  });
  const quality = (signal, whole, wholeName) => metric(
    SIGNALS[signal].toUpperCase(), share(t[signal], whole), `${t[signal]} of ${whole} ${wholeName}`, whole ? '%' : '', false,
    t[signal] ? traceLink({ since, signal }) : '',
  );
  const tokens = t.input_tokens + t.output_tokens;
  const thousands = v => Math.round(v).toLocaleString();
  const count = v => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  const errors = m.error_types.map(
    e => `<div class="split" style="justify-content:space-between;margin:12px 0"><span>${esc(STOPPED.includes(e.key) ? `Stopped by the caller (${e.key})` : e.key === 'Unknown' ? 'No failing step recorded' : e.key)}</span><span>${badge(e.requests, 'error')}</span></div>`,
  ).join('');
  const periods = [[1, 'Today'], [7, 'Last 7 days'], [30, 'Last 30 days'], [90, 'Last 90 days']];
  return title('LIVE OVERVIEW', 'How is it going?', `${session.admin ? 'Everyone\'s requests, because you are an admin.' : 'Your own requests.'} Times and scores cover successful requests.`,
    `<select id="live-days" aria-label="Period">${periods.map(([d, name]) => `<option value="${d}" ${d === liveDays ? 'selected' : ''}>${name}</option>`).join('')}</select>`)
    + `<div class="metrics">${metric('REQUESTS', t.requests, m.users ? `${m.users.length} active user${m.users.length === 1 ? '' : 's'}` : 'In this period', '', false, t.requests ? traceLink({ since }) : '')}`
    + metric('ERROR RATE', share(t.errors, t.requests), `${t.errors} of ${t.requests} requests`, t.requests ? '%' : '', false, t.errors ? traceLink({ since, status: 'ERROR' }) : '')
    + metric('RESPONSE TIME', timed(t.duration_p50_ms), slowest(t.duration_p95_ms))
    + metric('TIME TO FIRST TOKEN', timed(t.ttft_p50_ms), `${slowest(t.ttft_p95_ms)}${t.ttft_requests ? ` · recorded by ${t.ttft_requests} of ${t.requests}` : ''}`)
    + metric('SEARCH TIME', timed(t.search_p50_ms), 'Finding matching passages')
    + metric('ANSWER TIME', timed(t.answer_p50_ms), 'Waiting for and writing the answer')
    + metric('WRITING SPEED', t.tokens_per_second == null ? '—' : fmt(t.tokens_per_second, 0), 'After the first token', t.tokens_per_second == null ? '' : ' tokens/s')
    + metric('TOKENS PER REQUEST', t.token_requests ? thousands(tokens / t.token_requests) : '—', `${thousands(t.input_tokens)} in · ${thousands(t.output_tokens)} out in total`)
    + quality('uncited', t.answers, 'document chat answers')
    + quality('unknown', t.answers, 'document chat answers')
    + quality('cut_off', t.finished, 'requests hit the length limit')
    + metric('SEARCH MATCH SCORE', fmt(t.match_score, 2), 'Best passage per question, document chat')
    + '</div>'
    + `<div class="grid-2">${panel('Requests per day', 'Hover over a bar for its value', `<div class="panel-body">${dailyChart(days, [{ name: 'Succeeded', color: '#2b8c7c', value: d => d.requests - d.errors }, { name: 'Failed', color: '#c96c68', value: d => d.errors }], 'Requests per day', count, true)}</div>`)}`
    + `${panel('Errors by type', 'Innermost failing step', `<div class="panel-body">${errors || '<p class="muted">No errors in this period.</p>'}</div>`)}</div>`
    + `<div class="grid-2">${panel('Speed per day', 'Typical request, in seconds', `<div class="panel-body">${dailyChart(days, [{ name: 'Response time', color: '#2b8c7c', value: d => d.duration_p50_ms }, { name: 'Time to first token', color: '#d3ac77', value: d => d.ttft_p50_ms }], 'Response time and time to first token per day', seconds)}</div>`)}`
    + `${panel('Tokens per day', 'Reported by the model', `<div class="panel-body">${dailyChart(days, [{ name: 'Input', color: '#2b8c7c', value: d => d.input_tokens }, { name: 'Output', color: '#d3ac77', value: d => d.output_tokens }], 'Tokens per day', thousands, true)}</div>`)}</div>`
    + panel('By project', 'Which application the requests came from', groupTable('Project', m.projects, g => ({ since, project: g.key })))
    + '<div class="section-gap"></div>'
    + panel('By model', 'Requests that recorded a model', groupTable('Model', m.models, g => ({ since, model: g.key })))
    + (m.users ? `<div class="section-gap"></div>${panel('By user', 'Visible to admins only', groupTable('User', m.users, g => ({ since, search: g.key === 'Removed user' ? '' : g.key })))}` : '');
}

function traceFilterNotice() {
  const { since, signal, status, project, model } = traceFilter;
  if (!since) return '';
  const parts = [SIGNALS[signal] || (status ? 'Errors' : 'Requests'), project, model].filter(Boolean).join(' · ');
  return `<div class="notice"><span><strong>${esc(parts)}</strong> since ${esc(new Date(since).toLocaleDateString())}</span><button class="link view-traces" data-filter="{}">Show all traces</button></div>`;
}

function applicationTraceView() {
  const scope = session.admin ? 'Everyone\'s traces, because you are an admin' : 'Only you and admins can see these traces';
  return title('APPLICATION TELEMETRY', 'See your pipeline.', 'Inspect instrumented application requests without a benchmark or evaluation run.')
    + `<div class="notice">Only instrumented stages are shown. Content is captured only when explicitly enabled by your application; missing data is not inferred.</div>`
    + traceFilterNotice()
    + `<div class="filters"><input id="app-trace-search" type="search" placeholder="Search questions, projects or IDs, then press Enter" aria-label="Search traces"><select id="app-trace-status" aria-label="Status"><option value="">Any status</option><option value="OK">OK</option><option value="ERROR">Errors only</option></select><select id="app-trace-days" aria-label="Period"><option value="">Any time</option><option value="1">Last 24 hours</option><option value="7">Last 7 days</option><option value="30">Last 30 days</option></select></div>`
    + panel('Application traces', `${scope} · latest 100 matches`, '<div id="app-trace-table"></div>');
}

async function loadApplicationTraces() {
  const { since, signal, project, model } = traceFilter;
  const known = Object.entries({ since, signal, project, model }).filter(([, value]) => value);
  const query = new URLSearchParams([...known, ['limit', 100], ['search', $('#app-trace-search').value]]);
  const days = $('#app-trace-days').value;
  if ($('#app-trace-status').value) query.set('status', $('#app-trace-status').value);
  if (days) query.set('since', new Date(Date.now() - days * 86400000).toISOString());
  const items = await api(`/api/v1/application-traces?${query}`);
  const rows = items.map(
    t => `<tr><td style="max-width:350px;white-space:normal"><div class="name">${esc(t.question || t.name)}</div><span class="mono">${esc(t.id.slice(0, 12))}</span></td>${session.admin ? `<td>${esc(t.user || 'No owner')}</td>` : ''}<td>${esc(t.project)}</td><td>${esc(new Date(t.started_at).toLocaleString())}</td><td>${fmt(t.duration_ms / 1000, 1)} s</td><td>${t.ttft_ms == null ? '—' : `${fmt(t.ttft_ms / 1000, 1)} s`}</td><td>${esc(t.model || '—')}<div class="mono">${esc(t.input_tokens ?? '—')} in / ${esc(t.output_tokens ?? '—')} out</div></td><td>${badge(t.status, t.status === 'ERROR' ? 'error' : '')}</td><td><button class="link open-app-trace" data-id="${esc(t.id)}">Inspect →</button></td></tr>`,
  ).join('');
  $('#app-trace-table').innerHTML = rows
    ? `<div class="table-scroll"><table><thead><tr><th>Request</th>${session.admin ? '<th>User</th>' : ''}<th>Project</th><th>Started</th><th>Duration</th><th>TTFT</th><th>Model / tokens</th><th>Status</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`
    : '<p class="muted">No matching traces. Ask a document question, or instrument your application using the tracing quickstart.</p>';
  document.querySelectorAll('.open-app-trace').forEach(b => {
    b.onclick = () => openApplicationTrace(b.dataset.id).catch(showError);
  });
}

async function openApplicationTrace(id) {
  const t = await api('/api/v1/application-traces/' + encodeURIComponent(id));
  const attempts = t.model_attempts || [];
  const content = { ...(t.content || {}) };
  t.spans.forEach(s => {
    Object.entries(s.content || {}).forEach(([k, v]) => {
      if (content[k] !== v) content[k in content ? `${s.name} ${k}` : k] = v;
    });
  });
  const flags = [];
  if (t.status === 'ERROR') flags.push('pipeline_error');
  if (t.truncated) flags.push('trace_truncated');
  renderTraceDetail({
    request_id: t.id,
    case_id: t.project,
    question: content.question || t.name,
    answer: content.answer || (t.status === 'ERROR' ? '' : 'Response content was not captured.'),
    reference: 'Not available: live application requests have no labeled answer.',
    flags,
    latency_ms: t.duration_ms,
    usage: {
      model: attempts.at(-1)?.model || 'model not recorded',
      token_source: attempts.some(a => a.input_tokens != null || a.output_tokens != null) ? 'provider' : 'no',
    },
    content,
    request_metadata: { project: t.project, name: t.name, started_at: t.started_at, status: t.status, ...(t.attributes || {}) },
    spans: t.spans,
    retrieval_candidates: t.retrieval_candidates || [],
    model_attempts: attempts,
    metrics: {},
    metrics_note: 'Not evaluated: quality scores need labeled questions. Submit predictions through Integrations to score this pipeline.',
  });
}

function evaluation() {
  const r = selectedRun();
  const isExternal = r.config.mode === 'external';
  const names = {
    recall_at_k: 'Retrieval recall @ k',
    mrr: 'Mean reciprocal rank',
    ndcg: 'Normalized DCG',
    lexical_f1_proxy: 'Lexical F1 proxy',
    citation_validity_proxy: 'Citation ID validity proxy',
    abstention_accuracy: 'Unanswerable abstention accuracy',
    ragas_faithfulness: 'RAGAS · Faithfulness',
    ragas_answer_relevancy: 'RAGAS · Response relevancy',
    ragas_context_recall: 'RAGAS · Context recall',
  };
  const metricRows = Object.entries(names).map(([k, n]) => {
    const v = r.summary[k];
    const source = k.startsWith('ragas') ? 'LLM judge' : k.includes('proxy') ? 'Heuristic' : 'Authored labels';
    return `<tr><td>${esc(n)}</td><td>${fmt(v?.mean)}</td><td>${v ? `${fmt(v.low)} – ${fmt(v.high)}` : 'Not evaluated'}</td><td>${v?.n ?? '—'}</td><td>${badge(source, k.includes('proxy') ? 'warn' : 'neutral')}</td></tr>`;
  }).join('');
  const gatesBody = Object.entries(r.gates).map(
    ([k, v]) => `<div class="split" style="justify-content:space-between;margin:12px 0"><span>${esc(k.replaceAll('_', ' '))} <small class="muted">(${esc(v.threshold)})</small></span>${badge(v.passed ? 'Passed' : 'Failed', v.passed ? '' : 'warn')}</div>`,
  ).join('');
  const usageBody = isExternal
    ? `<div class="panel-body">${esc(`Generation usage and cost are not collected by this adapter. Caller-reported pipeline p95: ${fmt(r.summary.source_pipeline_p95_ms, 2)} ms (${r.summary.source_latency_n || 0} reported records). Span timings measure Observatory evaluation only.`)}</div>`
    : `<div class="panel-body prose"><p>Input: <strong>${esc(r.summary.input_tokens)}</strong> tokens<br>Output: <strong>${esc(r.summary.output_tokens)}</strong> tokens<br>Generator cost: <strong>${r.summary.generator_cost_usd == null ? 'Unpriced' : `$${fmt(r.summary.generator_cost_usd, 6)}`}</strong></p><p>${r.config.mode === 'offline' ? 'Offline counts use a word tokenizer as a labeled estimate. No provider calls are made.' : 'Live token counts come from provider usage. Supply model-specific input/output rates to estimate generation cost.'}</p></div>`;

  return title('BENCHMARK EVALUATION', 'Quality, with context.', 'Separate retrieval labels, lexical diagnostics, and LLM judge scores. Missing scores stay missing.')
    + `<div class="filters">${runPicker()}</div>`
    + panel('Metric estimates', '95% percentile bootstrap interval · 2000 draws · seed 42', `<div class="table-scroll"><table><thead><tr><th>Metric</th><th>Mean</th><th>95% confidence interval</th><th>N</th><th>Source</th></tr></thead><tbody>${metricRows}</tbody></table></div>`)
    + `<div class="section-gap"></div><div class="grid-2">${panel('Release gates', 'Demonstration thresholds, not production certification', `<div class="panel-body">${gatesBody}</div>`)}${panel('Usage accounting', 'Generator usage only · evaluator costs are not included', usageBody)}</div>`;
}

async function drift() {
  const d = await api('/api/v1/drift');
  const bars = d.psi.bins.map(
    (bin, i) => `<div class="bar-row"><span>${esc(bin)} tokens</span><div><div class="track" style="margin-bottom:5px"><div class="fill" style="width:${d.psi.reference[i] * 100}%"></div></div><div class="track"><div class="fill" style="width:${d.psi.current[i] * 100}%;background:#d3ac77"></div></div></div><span class="mono">${pct(d.psi.current[i])}</span></div>`,
  ).join('');
  return title('DISTRIBUTION DIAGNOSTICS', 'Watch what changes.', 'Inspect cohort differences before interpreting changes in evaluation quality.')
    + `<div class="notice"><strong>${esc(d.warning)}</strong></div>`
    + `<div class="metrics">${metric('QUERY LENGTH · PSI', fmt(d.psi.value), 'Fixed bins · 0.5 pseudocount')}${metric('REFERENCE COHORT', d.psi.reference_n, 'Authored dev questions')}${metric('CURRENT COHORT', d.psi.current_n, 'Authored held-out test questions')}${metric('PRODUCTION TELEMETRY', '—', 'No production traffic connected')}</div>`
    + panel('Query-length distribution', 'Fraction of content-token lengths in fixed bins', `<div class="panel-body">${bars}<div class="legend"><span><i class="teal"></i>Dev split</span><span><i class="sand"></i>Test split</span></div></div>`);
}

function methodology() {
  const r = selectedRun();
  const retrievalIntro = r.config.mode === 'external'
    ? 'This run evaluates supplied predictions from the caller’s pipeline. Observatory did not build or invoke its retriever.'
    : `Compare TF-IDF cosine, BM25 (k₁=1.5, b=0.75), and reciprocal rank fusion (constant 60). Index statistics are fitted only on the selected evidence corpus (${r.dataset?.documents ?? 16} chunks), without evaluation labels.`;
  return title('RESEARCH NOTES', 'Built to be inspected.', 'A small, reproducible foundation for a serious LLM evaluation workflow.')
    + `<div class="method-grid">`
    + panel('01 / Retrieval experiments', 'No answers or relevance labels enter the retriever.', `<div class="panel-body prose"><p>${esc(retrievalIntro)}</p><p>Sweep k ∈ {1, 3, 5} on dev. Pick a candidate, then run that configuration on the held-out test split. This baseline uses sparse retrieval; adding dense embeddings and a learned reranker is a natural extension.</p></div>`)
    + panel('02 / Statistical evaluation', 'Authored relevance judgments and reference answers.', `<div class="panel-body prose"><p>Recall @ k measures document coverage. MRR measures the first relevant rank; nDCG measures ranking utility. Unanswerable cases are excluded from retrieval averages and scored for abstention separately.</p><p>Confidence intervals use question-level percentile bootstrap with 2000 draws, seed 42. Comparisons resample paired question deltas. Tiny cohorts and exploratory comparisons limit the conclusions.</p></div>`)
    + panel('03 / MLflow and RAGAS', 'Two integrations with distinct roles.', `<div class="panel-body prose"><p>MLflow logs experiment parameters, dataset/code fingerprints, aggregate metrics, prompt and benchmark artifacts. Nested spans capture guard, retrieval, generation and evaluation under one request.</p><p>RAGAS evaluates faithfulness, response relevancy and context recall using an explicitly configured LLM judge and embeddings. Offline lexical F1 and citation ID validity are diagnostics; they are not semantic faithfulness.</p><p><a href="https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/manual-tracing/" target="_blank" rel="noreferrer">MLflow tracing docs ↗</a> · <a href="https://docs.ragas.io/en/v0.2.15/concepts/metrics/available_metrics/faithfulness/" target="_blank" rel="noreferrer">Pinned RAGAS API docs ↗</a></p></div>`)
    + panel('04 / Provenance and limits', 'Prototype for research and portfolio demonstrations.', `<div class="panel-body prose"><p>Dataset SHA-256:</p><pre>${esc(r.dataset_sha256)}</pre><p>Code SHA-256:</p><pre>${esc(r.code_sha256)}</pre><p>Prompt: ${esc(r.config.prompt_version)} · Python: ${esc(r.python)}</p><p>Pattern-based input signals are diagnostic only. The redactor covers email addresses and sensitive dictionary keys, not comprehensive PII. Use synthetic data; traces retain questions, evidence and answers locally.</p></div>`)
    + `</div>`;
}

async function render() {
  const titles = {
    overview: 'Overview',
    workbench: 'Run experiments',
    integration: 'Integrations',
    live: 'Live overview',
    apptraces: 'Application traces',
    experiments: 'Experiments',
    traces: 'Trace explorer',
    evaluation: 'Evaluation',
    drift: 'Distribution shift',
    methodology: 'Methodology',
  };
  $('#breadcrumb').textContent = titles[view];
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  if (!runs.length && !['workbench', 'integration', 'live', 'apptraces'].includes(view)) {
    $('#main').innerHTML = title('EVALUATION WORKSPACE', 'Understand every answer.', 'Your local RAG evaluation workspace.') + empty();
    return;
  }
  traces = selected ? await api(`/api/v1/traces?run=${encodeURIComponent(selected)}`) : [];
  const dataset = selectedRun()?.dataset;
  document.querySelector('.sidebar-bottom small').textContent = dataset
    ? `${dataset.name} · ${dataset.cases} questions · ${dataset.documents} evidence chunks`
    : 'Bundled benchmark · 24 questions · 16 documents';
  const views = {
    overview,
    workbench,
    integration,
    live: liveView,
    apptraces: applicationTraceView,
    experiments,
    traces: traceView,
    evaluation,
    drift,
    methodology,
  };
  $('#main').innerHTML = await views[view]();
  bind();
  bindWorkbench();
  bindConnector();
}

function bind() {
  const picker = $('#run-select');
  if (picker) picker.onchange = () => { selected = picker.value; render().catch(showError); };
  ['#go-experiments', '#all-experiments'].forEach(s => {
    const b = $(s);
    if (b) b.onclick = () => navigate('experiments');
  });
  document.querySelectorAll('.inspect-run').forEach(b => {
    b.onclick = () => { selected = b.dataset.id; navigate('traces'); };
  });
  bindTraces();
  if ($('#live-days')) {
    $('#live-days').onchange = e => { liveDays = Number(e.target.value); render().catch(showError); };
  }
  document.querySelectorAll('.view-traces').forEach(b => {
    b.onclick = () => { traceFilter = JSON.parse(b.dataset.filter); navigate('apptraces'); };
  });
  if ($('#app-trace-search')) {
    $('#app-trace-search').value = traceFilter.search || '';
    $('#app-trace-status').value = traceFilter.status || '';
    const load = () => loadApplicationTraces().catch(showError);
    ['#app-trace-search', '#app-trace-status', '#app-trace-days'].forEach(id => { $(id).onchange = load; });
    load();
  }
  if ($('#trace-search')) {
    const filter = () => {
      const term = $('#trace-search').value.toLowerCase();
      const status = $('#trace-filter').value;
      const matching = traces.filter(
        t => (t.question + ' ' + t.case_id + ' ' + t.trace_id).toLowerCase().includes(term)
          && (status === 'all' || (status === 'flagged' ? t.flags.length : t.status === 'ERROR')),
      );
      $('#trace-table').innerHTML = traceTable(matching);
      bindTraces();
    };
    $('#trace-search').oninput = filter;
    $('#trace-filter').onchange = filter;
  }
  if ($('#compare')) {
    $('#compare').onclick = async () => {
      try {
        const c = await api(`/api/v1/compare?baseline=${encodeURIComponent($('#baseline').value)}&candidate=${encodeURIComponent($('#candidate').value)}`);
        const v = c.paired_delta;
        const verdict = v.low > 0
          ? 'The interval is above zero for this benchmark.'
          : v.high < 0
            ? 'The candidate regresses on this benchmark.'
            : 'The interval includes zero; the direction remains uncertain.';
        $('#comparison-result').innerHTML = `<div class="stat-result"><span class="eyebrow">PAIRED RECALL DELTA</span><strong>${v.mean >= 0 ? '+' : ''}${fmt(v.mean)}</strong><p>95% CI [${fmt(v.low)}, ${fmt(v.high)}] · ${v.n} paired answerable questions</p><p>${esc(c.interpretation)}</p><p>${verdict}</p></div>`;
      } catch (e) {
        $('#comparison-result').innerHTML = `<p class="error-message">${esc(e.message)}</p>`;
      }
    };
  }
}

function bindTraces() {
  document.querySelectorAll('.open-trace').forEach(b => {
    b.onclick = () => openTrace(b.dataset.id).catch(showError);
  });
}

async function openTrace(id) {
  renderTraceDetail(await api('/api/v1/trace/' + encodeURIComponent(id)));
}

function renderTraceDetail(t) {
  const duration = Math.max(t.latency_ms, 0.001);
  const root = t.spans[0];
  const content = t.content || {};
  const contentDetails = Object.entries(content).map(
    ([k, v]) => `<details><summary>${esc(k.replaceAll('_', ' '))}</summary><pre>${esc(v)}</pre></details>`,
  ).join('');
  const candidates = t.retrieval_candidates || [];
  const candidateDetails = candidates.map(
    (d, i) => `<div class="evidence"><strong>#${i + 1} [${esc(d.chunk_id)}]</strong> <span class="mono">score ${fmt(d.score, 5)}</span><p>${esc(d.text)}</p>${d.source ? `<p class="page-note">${esc(d.source)}</p>` : ''}</div>`,
  ).join('');
  const attempts = t.model_attempts && t.model_attempts.length
    ? t.model_attempts.map(
      (a, i) => `<div class="evidence"><strong>Attempt ${i + 1}: ${esc(a.provider || a.model || 'unknown')}</strong><p class="mono">${esc(a.model || '')} · ${fmt(a.latency_ms, 2)} ms · ${esc(a.status || 'OK')}</p>${a.provider_request_id ? `<p>Provider request: ${esc(a.provider_request_id)}</p>` : ''}<p>Time to first token (TTFT): ${a.ttft_ms == null ? '—' : `${fmt(a.ttft_ms, 0)} ms`}</p><p>Tokens: ${esc(a.input_tokens ?? '—')} input / ${esc(a.output_tokens ?? '—')} output · finish: ${esc(a.finish_reason || '—')}</p></div>`,
    ).join('')
    : '<p class="page-note">No provider attempt metadata was reported.</p>';
  const spanRows = t.spans.map(s => {
    const leftPct = Math.min(100, s.start_ms / duration * 100);
    const widthPct = Math.max(0.3, Math.min(100 - leftPct, s.duration_ms / duration * 100));
    return `<div class="span-row"><span style="padding-left:${s.parent_id ? 12 : 0}px">${s.parent_id ? '↳ ' : ''}${esc(s.name)}</span><div class="span-track"><div class="span-fill ${s.status === 'ERROR' ? 'error' : ''}" style="left:${leftPct}%;width:${widthPct}%"></div></div><span class="span-duration">${fmt(s.duration_ms, 3)} ms</span></div>`;
  }).join('');
  const evaluationRows = Object.entries(t.metrics).map(
    ([k, v]) => `<div class="split" style="justify-content:space-between;margin:9px 0;font-size:11px"><span>${esc(k.replaceAll('_', ' '))}</span><strong>${fmt(v)}</strong></div>`,
  ).join('') || `<p class="page-note">${esc(t.metrics_note || 'No metrics recorded.')}</p>`;

  $('#trace-detail').innerHTML = `<div class="eyebrow">${esc(t.request_id || t.trace_id)} / ${esc(t.case_id)}</div><div class="trace-q">${esc(t.question)}</div><div class="answer"><h3>Generated response</h3>${esc(t.answer || 'No response: pipeline failed.')}</div><div class="trace-grid"><div><h3>Reference answer</h3><p class="prose">${esc(t.reference)}</p></div><div><h3>Request signals</h3>${t.flags.length ? t.flags.map(f => badge(f.replaceAll('_', ' '), 'warn')).join(' ') : badge('No flags')}<p class="mono">${fmt(t.latency_ms, 3)} ms${t.model_attempts?.at(-1)?.ttft_ms == null ? '' : ` · TTFT ${fmt(t.model_attempts.at(-1).ttft_ms, 0)} ms`} · ${esc(t.usage.model)} · ${esc(t.usage.token_source)} tokens</p></div></div><h3>Captured request content</h3>${contentDetails || '<p class="page-note">No content captured.</p>'}<details><summary>Request metadata</summary><pre>${esc(JSON.stringify(t.request_metadata || {}, null, 2))}</pre></details><h3>Connected span tree</h3>${spanRows}<p class="page-note">Root span ${esc(root?.id || 'not recorded')} · parent/child IDs and measured offsets are persisted with every request.</p><div class="trace-grid" style="margin-top:24px"><div><h3>Retrieval candidates</h3>${candidateDetails || '<p class="page-note">No retrieval candidates recorded.</p>'}</div><div><h3>Model attempts</h3>${attempts}<h3 style="margin-top:20px">Evaluation</h3>${evaluationRows}<details><summary>Inspect span payloads</summary><pre>${esc(JSON.stringify(t.spans, null, 2))}</pre></details></div></div>`;
  $('#trace-dialog').showModal();
}

function navigate(v) {
  if (jobTimer) {
    clearInterval(jobTimer);
    jobTimer = null;
  }
  if (!session) return showSignIn();
  view = v;
  render().then(() => window.scrollTo(0, 0)).catch(showError);
}

function showError(e) {
  if (e.status === 401) return showSignIn();
  $('#main').innerHTML = `<p class="error-message">${esc(e.message)}</p>`;
}

async function refresh() {
  [runs, datasets, session] = await Promise.all([
    api('/api/v1/runs'),
    api('/api/v1/datasets'),
    api('/api/v1/session'),
  ]);
  if (!runs.some(r => r.id === selected)) selected = runs[0]?.id || '';
  await render();
}

function datasetOptions(id = '') {
  return datasets.map(
    d => `<option value="${esc(d.id)}" ${d.id === id ? 'selected' : ''}>${esc(d.name)} · ${d.documents} chunks · ${d.cases} questions · ${esc(d.id.slice(0, 6))}</option>`,
  ).join('');
}

function integrationOptions(prefix) {
  const c = session?.capabilities || {};
  return `<div class="switches"><label><input type="checkbox" id="${prefix}-ragas" ${c.ragas && c.judge_ready ? '' : 'disabled'}> RAGAS judge</label><label><input type="checkbox" id="${prefix}-mlflow" ${c.mlflow ? '' : 'disabled'}> MLflow tracking</label></div><p class="page-note">${esc(c.provider)}: ${esc(c.provider_status)}. Generator: ${esc(c.generator_model)}; judge: ${esc(c.judge_model)}; embeddings: ${esc(c.embedding_model)}. ${c.ragas ? 'RAGAS installed.' : 'Install requirements.txt for RAGAS.'} ${c.mlflow ? 'MLflow installed; its server must also be running.' : 'MLflow not installed.'} ${c.provider === 'ollama' ? 'Generation and judging use your local Ollama service. MLflow receives experiment evidence when enabled.' : 'Enabled integrations can transmit evidence and incur provider charges.'}</p>`;
}

function workbench() {
  const limits = session?.limits || { file_mib: 10, total_upload_mib: 20, chunks: 10000, cases_per_job: 500, pending_jobs: 8, workers: 1 };
  const formats = session.formats.join(', ');
  return title('EXPERIMENT WORKBENCH', 'Run your own study.', 'Import documents, review the evidence, label questions, and launch a tracked experiment here.')
    + `<div class="notice"><span><strong>Local execution</strong> · ${limits.workers} background worker. Up to ${limits.pending_jobs} pending jobs, ${limits.cases_per_job} questions per job, and ${limits.chunks.toLocaleString()} evidence chunks.</span><span>Progress updates automatically</span></div>`
    + `<div class="grid-2">`
    + panel(
      '1 / Choose or upload a dataset',
      'Supported files are normalized to evidence chunks with source locations.',
      `<div class="panel-body"><label for="dataset-choice">Registered benchmarks</label><div class="filters"><select id="dataset-choice">${datasetOptions(draftId)}</select><button class="primary" id="load-dataset">Open benchmark</button></div><label for="benchmark-file">Or open a labeled benchmark JSON</label><input id="benchmark-file" type="file" accept=".json"><hr><form id="upload-form"><label for="dataset-name">New dataset name</label><input id="dataset-name" required value="My document study"><label for="document-files">Documents (${esc(formats)})</label><input id="document-files" type="file" multiple required accept="${esc(session.formats.join(','))}"><div class="form-grid"><label>Chunk words<input id="chunk-words" type="number" value="300" min="1" max="3000"></label><label>Overlap words<input id="overlap-words" type="number" value="50" min="0"></label></div><button class="primary" type="submit">Import documents</button><p class="page-note">${limits.file_mib} MiB per file · ${limits.total_upload_mib} MiB total. Office/PDF parsers must be installed. Scanned PDFs need OCR first.</p></form><div id="upload-message" role="status"></div></div>`,
    )
    + panel(
      '3 / Configure and launch',
      'Use dev for selection; reserve test for the chosen configuration.',
      `<div class="panel-body"><form id="launch-form"><label for="launch-dataset">Saved benchmark version</label><select id="launch-dataset" required>${datasetOptions(draftId)}</select><div class="form-grid"><label>Strategy<select id="launch-strategy"><option value="bm25">BM25</option><option value="tfidf">TF-IDF</option><option value="rrf">Rank fusion (RRF)</option></select></label><label>Top-k<input id="launch-k" type="number" min="1" value="3" required></label><label>Question split<select id="launch-split"><option>dev</option><option>test</option></select></label><label>Generation<select id="launch-mode"><option value="offline">Offline extractive baseline</option><option value="live" ${session.capabilities.generation_ready ? '' : 'disabled'}>Live LLM (${esc(session.capabilities.provider)} / ${esc(session.capabilities.generator_model)})</option></select></label></div>${integrationOptions('launch')}<button class="primary" type="submit">Run experiment →</button></form><div id="launch-message" role="status"></div><p class="page-note">Upload evidence and add labels before running it. A completed job can still fail quality gates; inspect its report.</p></div>`,
    )
    + `</div>`
    + panel('2 / Review evidence and author questions', 'Open a benchmark above. Changes are saved as an immutable dataset version.', `<div class="panel-body"><div id="dataset-preview">${draft ? previewDraft() : '<p class="muted">Open an existing benchmark or import documents to begin.</p>'}</div></div>`)
    + `<div class="section-gap"></div>`
    + panel('Background jobs', 'Latest 30 jobs · progress counts processed questions · page remains usable', `<div id="job-list" class="panel-body">Loading jobs…</div>`);
}

function previewDraft() {
  const chunksHtml = draft.documents.slice(0, 100).map(
    d => `<div class="evidence"><strong>${esc(d.id)}</strong> <span class="mono">${esc(d.source || '')} ${esc(JSON.stringify(d.location || {}))}</span><p>${esc(d.text)}</p></div>`,
  ).join('');
  return `<div class="filters"><strong>${esc(draft.name)}</strong>${badge(`${draft.documents.length} chunks`, 'neutral')}${badge(`${draft.cases.length} labeled questions`, 'neutral')}<button class="link" id="download-benchmark">Download JSON</button></div><details><summary>Inspect evidence chunks and source locations (first 100)</summary>${chunksHtml}</details><form id="question-form" class="question-form"><h3>Add a labeled question</h3><div class="form-grid"><label>Question ID<input id="question-id" required placeholder="q-dev-001"></label><label>Split<select id="question-split"><option>dev</option><option>test</option></select></label><label>Slice<select id="question-slice"><option>direct</option><option>paraphrase</option><option>multi-hop</option><option>adversarial</option><option>unanswerable</option></select></label><label>Relevant chunk IDs (comma separated)<input id="question-relevant" placeholder="Copy IDs from evidence; leave empty for unanswerable"></label></div><label for="question-text">Question</label><input id="question-text" required><label for="question-reference">Reference answer, independently checked against the source</label><input id="question-reference" required><button class="quiet" type="submit">＋ Add question to draft</button></form><details><summary>Edit full benchmark JSON</summary><textarea id="benchmark-editor" spellcheck="false" aria-label="Benchmark JSON">${esc(JSON.stringify(draft, null, 2))}</textarea></details><div class="filters" style="margin-top:16px"><button class="primary" id="save-benchmark">Save benchmark version</button><span id="save-message" role="status"></span></div>`;
}

const sampleRecords = [{
  case_id: 'external-q1',
  question: 'What is the annual leave entitlement?',
  response: '24 days per calendar year. [leave-policy-1]',
  contexts: [{ id: 'leave-policy-1', text: 'Annual leave entitlement is 24 days per calendar year.', source: 'policy.md' }],
  reference: '24 days per calendar year.',
  relevant_ids: ['leave-policy-1'],
  slice: 'direct',
  latency_ms: 120,
}];

function apiConnector() {
  return panel(
    'Connect through the API',
    'Save labels once. Your project sends only its actual predictions.',
    `<div class="panel-body prose"><p>1. Save a labeled benchmark in Run experiments, using your own pipeline's chunk IDs. Do not launch the built-in pipeline.</p><p>2. Choose that benchmark below and generate a Python HTTP example. No Observatory package installation is needed in your project.</p><div class="form-grid"><label>Saved benchmark<select id="connect-dataset">${datasetOptions(draftId)}</select></label><label>Question split<select id="connect-split"><option>test</option><option>dev</option></select></label><label>Project / corpus version<input id="connect-project" value="my-rag-corpus-v1" required></label></div><button class="primary" id="generate-connector">Generate API example</button><div id="connect-message" role="status"></div><div id="connect-example" hidden><p>3. Replace the <code>predict(question)</code> function with your own pipeline call. Return its answer and retrieved chunks in rank order, with stable IDs matching the labels. Run this code in your project's environment on this machine.</p><button class="quiet" id="copy-connector">Copy Python code</button><pre id="connect-code"></pre><p>The API requires one prediction for every question in the selected split. It never runs Observatory's retriever or generator. A job ID means accepted, not passed; inspect the results after completion.</p></div><p>This is a loopback-only connection, not a public ingestion endpoint. The script reads your API key from OBSERVATORY_API_KEY. Labels are excluded from the questions endpoint, but remain accessible to trusted local clients through the full benchmark API.</p></div>`,
  );
}

function connectorCode(baseUrl, datasetId, split, project) {
  return `import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = ${JSON.stringify(baseUrl)}
DATASET_ID = ${JSON.stringify(datasetId)}
SPLIT = ${JSON.stringify(split)}
PROJECT = ${JSON.stringify(project)}


def predict(question):
    # Replace this function with YOUR pipeline call.
    # Return {"response": answer, "contexts": [{"id": chunk_id, "text": text}]}
    # Include the actual retrieved chunks, not the gold evidence list.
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
    predictions.append({
        "case_id": case["id"],
        "response": result["response"],
        "contexts": result["contexts"],
        "latency_ms": (time.perf_counter() - start) * 1000,
    })

job = api("POST", "/api/v1/predictions", {
    "project": PROJECT,
    "dataset_id": DATASET_ID,
    "split": SPLIT,
    "predictions": predictions,
    "pipeline_config": {"version": "baseline"},
    "ragas": False,
    "mlflow": False,
})
print("Accepted job:", job["id"])
print("Open Observatory > Integrations > Recent jobs to inspect results.")
print("Or poll:", BASE_URL + "/api/v1/jobs/" + job["id"])
`;
}

function bindConnector() {
  if (!$('#generate-connector')) return;
  $('#generate-connector').onclick = async () => {
    try {
      const datasetId = $('#connect-dataset').value;
      const split = $('#connect-split').value;
      const project = $('#connect-project').value.trim();
      if (!project) throw Error('Enter a project / corpus version.');
      const result = await api('/api/v1/datasets/' + encodeURIComponent(datasetId) + '/questions?split=' + encodeURIComponent(split));
      $('#connect-code').textContent = connectorCode(window.location.origin, datasetId, split, project);
      $('#connect-example').hidden = false;
      message('#connect-message', `${result.cases.length} questions selected. Only IDs and questions are sent to your pipeline; evaluation labels stay in Observatory.`);
    } catch (e) {
      $('#connect-example').hidden = true;
      message('#connect-message', e.message, true);
    }
  };
  ['#connect-dataset', '#connect-split', '#connect-project'].forEach(s => {
    $(s).onchange = () => {
      $('#connect-example').hidden = true;
      message('#connect-message', 'Settings changed. Generate a new example.');
    };
  });
  $('#copy-connector').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('#connect-code').textContent);
      message('#connect-message', 'Python API example copied. Replace predict(question) before running it.');
    } catch (e) {
      message('#connect-message', 'Could not copy: ' + e.message + '. Select and copy the code manually.', true);
    }
  };
}

function integration() {
  return title('CONNECT YOUR PROJECT', 'Keep your pipeline. Evaluate its outputs.', 'Use the Python client or JSON API with LangChain, LlamaIndex, custom Python, or any system that returns an answer and retrieved contexts.')
    + apiConnector()
    + `<div class="notice"><span><strong>External evaluation</strong> · Your project runs retrieval and generation. Observatory evaluates the supplied outputs. Original internal spans are not reconstructed.</span></div>`
    + `<div class="grid-2">`
    + panel(
      'Python integration',
      'Install this project into your existing virtual environment using pip install -e PATH.',
      `<div class="panel-body prose"><pre>from observatory.client import ObservatoryClient\n\nclient = ObservatoryClient("http://127.0.0.1:8000")\njob = client.evaluate(\n    project="support-rag-v1",\n    records=records,  # schema shown on the right\n    pipeline_config={"retriever": "your-retriever"},\n    ragas=False,\n    mlflow=False,\n)\nprint(client.wait(job["id"]))</pre><p>Use <code>evaluate_pipeline(project, benchmark, pipeline)</code> to run a callback locally on labeled questions. The callback receives only the question and returns <code>{response, contexts}</code>.</p><p>REST: <code>POST /api/v1/evaluations</code> returns a job ID. Poll <code>GET /api/v1/jobs/ID</code>. The client bootstraps the local session token automatically.</p><p>This service listens on loopback. Its session token prevents cross-site writes; it is not user authentication or a remotely deployable security model.</p><p>Use stable context IDs matching your gold labels. Version your source corpus in <code>project</code> when it changes. Supplied pipeline latency is retained separately from measured evaluation time.</p></div>`,
    )
    + panel(
      'Submit existing outputs',
      'Paste a JSON array, or import JSON/JSONL exported by your application.',
      `<div class="panel-body"><form id="external-form"><label for="external-project">Project / corpus version</label><input id="external-project" value="my-existing-rag-v1" required><label for="external-file">Import saved records (optional)</label><input id="external-file" type="file" accept=".json,.jsonl"><label for="external-records">Evaluation records</label><textarea id="external-records" spellcheck="false" required>${esc(JSON.stringify(sampleRecords, null, 2))}</textarea>${integrationOptions('external')}<button class="primary" type="submit">Evaluate supplied outputs →</button><div id="external-message" role="status"></div></form></div>`,
    )
    + `</div>`
    + panel('Recent jobs', 'Completed evaluations appear in Experiments and Trace explorer.', `<div id="job-list" class="panel-body">Loading jobs…</div>`);
}

function message(id, text, error = false) {
  const target = $(id);
  if (target) target.innerHTML = `<p class="${error ? 'error-message' : 'page-note'}">${esc(text)}</p>`;
}

function localFileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.onerror = () => reject(Error('Could not read file'));
    reader.readAsDataURL(file);
  });
}

async function loadDraft(id) {
  draft = await api('/api/v1/datasets/' + encodeURIComponent(id));
  draftId = id;
  navigate('workbench');
}

function readDraftEditor() {
  const editor = $('#benchmark-editor');
  return editor ? JSON.parse(editor.value) : draft;
}

function downloadJSON(data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'benchmark.json';
  link.click();
  URL.revokeObjectURL(url);
}

async function loadJobs() {
  if (!$('#job-list')) return;
  const jobs = await api('/api/v1/jobs');
  const rows = jobs.map(j => {
    const tone = j.status === 'FAILED' ? 'error' : j.status === 'COMPLETE' ? '' : 'neutral';
    const action = { QUEUED: 'cancel', RUNNING: 'cancel', FAILED: 'retry', CANCELLED: 'retry' }[j.status];
    const outcome = j.run_id
      ? `<button class="link job-result" data-run="${esc(j.run_id)}">Inspect results →</button>`
      : esc(j.error || '—');
    return `<tr><td class="mono">${esc(j.id.slice(0, 12))}</td><td>${badge(j.status, tone)}</td><td>${j.progress} / ${j.total}</td><td>${outcome} ${action ? `<button class="link job-action" data-id="${esc(j.id)}" data-action="${action}">${action === 'cancel' ? 'Cancel' : 'Retry'}</button>` : ''}</td></tr>`;
  }).join('');
  $('#job-list').innerHTML = jobs.length
    ? `<div class="table-scroll"><table><thead><tr><th>Job</th><th>Status</th><th>Progress</th><th>Result / error</th></tr></thead><tbody>${rows}</tbody></table></div>`
    : '<p class="muted">No jobs yet. Configure an experiment above.</p>';
  document.querySelectorAll('.job-action').forEach(b => {
    b.onclick = () => post(`/api/v1/jobs/${b.dataset.id}/${b.dataset.action}`, {}).then(loadJobs).catch(showError);
  });
  document.querySelectorAll('.job-result').forEach(b => {
    b.onclick = async () => {
      runs = await api('/api/v1/runs');
      selected = b.dataset.run;
      navigate('traces');
    };
  });
}

function bindWorkbench() {
  if (jobTimer) {
    clearInterval(jobTimer);
    jobTimer = null;
  }
  if (!['workbench', 'integration'].includes(view)) return;
  loadJobs().catch(e => message('#job-list', e.message, true));
  jobTimer = setInterval(() => loadJobs().catch(() => {}), 2500);

  if ($('#load-dataset')) {
    $('#load-dataset').onclick = () => loadDraft($('#dataset-choice').value).catch(e => message('#upload-message', e.message, true));
  }
  if ($('#benchmark-file')) {
    $('#benchmark-file').onchange = async e => {
      try {
        draft = JSON.parse(await e.target.files[0].text());
        draftId = '';
        navigate('workbench');
      } catch (err) {
        message('#upload-message', err.message, true);
      }
    };
  }
  if ($('#upload-form')) {
    $('#upload-form').onsubmit = async e => {
      e.preventDefault();
      const button = e.submitter;
      button.disabled = true;
      message('#upload-message', 'Reading and extracting documents…');
      try {
        const limits = session?.limits || { file_mib: 10, total_upload_mib: 20 };
        const maxFileBytes = limits.file_mib * 1024 * 1024;
        const maxUploadBytes = limits.total_upload_mib * 1024 * 1024;
        const files = Array.from($('#document-files').files);
        if (files.some(f => f.size > maxFileBytes) || files.reduce((n, f) => n + f.size, 0) > maxUploadBytes) {
          throw Error(`Upload limit: ${limits.file_mib} MiB per file, ${limits.total_upload_mib} MiB total`);
        }
        const encoded = await Promise.all(files.map(async f => ({ name: f.name, content_base64: await localFileBase64(f) })));
        const result = await post('/api/v1/uploads', {
          name: $('#dataset-name').value,
          files: encoded,
          chunk_words: Number($('#chunk-words').value),
          overlap_words: Number($('#overlap-words').value),
        });
        draft = result.benchmark;
        draftId = result.id;
        datasets = await api('/api/v1/datasets');
        navigate('workbench');
      } catch (err) {
        message('#upload-message', err.message, true);
      } finally {
        button.disabled = false;
      }
    };
  }
  if ($('#question-form')) {
    $('#question-form').onsubmit = e => {
      e.preventDefault();
      try {
        draft = readDraftEditor();
        draft.cases.push({
          id: $('#question-id').value,
          split: $('#question-split').value,
          slice: $('#question-slice').value,
          question: $('#question-text').value,
          reference: $('#question-reference').value,
          relevant_ids: $('#question-relevant').value.split(',').map(s => s.trim()).filter(Boolean),
        });
        navigate('workbench');
      } catch (err) {
        message('#save-message', err.message, true);
      }
    };
  }
  if ($('#save-benchmark')) {
    $('#save-benchmark').onclick = async () => {
      try {
        draft = readDraftEditor();
        const result = await post('/api/v1/datasets', draft);
        draftId = result.id;
        datasets = await api('/api/v1/datasets');
        await render();
        message('#save-message', 'Saved. Select this version when launching.');
      } catch (err) {
        message('#save-message', err.message, true);
      }
    };
  }
  if ($('#download-benchmark')) {
    $('#download-benchmark').onclick = () => {
      try {
        downloadJSON(readDraftEditor());
      } catch (err) {
        message('#save-message', err.message, true);
      }
    };
  }
  if ($('#launch-dataset')) {
    const adjust = () => {
      const d = datasets.find(x => x.id === $('#launch-dataset').value);
      if (d) $('#launch-k').value = Math.min(Number($('#launch-k').value), d.documents);
    };
    $('#launch-dataset').onchange = adjust;
    adjust();
  }
  if ($('#launch-form')) {
    $('#launch-form').onsubmit = async e => {
      e.preventDefault();
      const b = e.submitter;
      b.disabled = true;
      try {
        const job = await post('/api/v1/experiments', {
          dataset_id: $('#launch-dataset').value,
          strategy: $('#launch-strategy').value,
          top_k: Number($('#launch-k').value),
          split: $('#launch-split').value,
          mode: $('#launch-mode').value,
          ragas: $('#launch-ragas').checked,
          mlflow: $('#launch-mlflow').checked,
        });
        message('#launch-message', `Queued job ${job.id.slice(0, 12)}. Follow progress below.`);
        await loadJobs();
      } catch (err) {
        message('#launch-message', err.message, true);
      } finally {
        b.disabled = false;
      }
    };
  }
  if ($('#external-file')) {
    $('#external-file').onchange = async e => {
      try {
        const text = await e.target.files[0].text();
        const records = text.trim().startsWith('[')
          ? JSON.parse(text)
          : text.split(/\r?\n/).filter(s => s.trim()).map(s => JSON.parse(s));
        $('#external-records').value = JSON.stringify(records, null, 2);
      } catch (err) {
        message('#external-message', err.message, true);
      }
    };
  }
  if ($('#external-form')) {
    $('#external-form').onsubmit = async e => {
      e.preventDefault();
      const b = e.submitter;
      b.disabled = true;
      try {
        const job = await post('/api/v1/evaluations', {
          project: $('#external-project').value,
          records: JSON.parse($('#external-records').value),
          ragas: $('#external-ragas').checked,
          mlflow: $('#external-mlflow').checked,
        });
        message('#external-message', `Queued evaluation ${job.id.slice(0, 12)}.`);
        await loadJobs();
      } catch (err) {
        message('#external-message', err.message, true);
      } finally {
        b.disabled = false;
      }
    };
  }
}

document.querySelectorAll('nav button').forEach(b => { b.onclick = () => { traceFilter = {}; navigate(b.dataset.view); }; });
$('#refresh').onclick = () => refresh().catch(showError);
$('#api-key').onclick = () => createApiKey().catch(showError);
$('#sign-out').onclick = () => api('/api/v1/session', { method: 'DELETE' }).then(() => location.reload()).catch(showError);
$('#close-dialog').onclick = () => $('#trace-dialog').close();
refresh().catch(showError);
