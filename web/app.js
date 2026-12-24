// AetherOS web app: one page, no build step, no dependencies.
// Everything it shows comes from the control plane's HTTP API, under the
// token this device was paired with. Text from the machine is always set
// as text, never as HTML.
'use strict';

const TOKEN_KEY = 'aether.token';
const MAX_EVENTS = 200;

const state = {
  token: localStorage.getItem(TOKEN_KEY) || '',
  /** What the token allows, from the machine's status. */
  scopes: [],
  view: 'chat',
  /** The conversation with the selected model. */
  messages: [],
  events: [],
  socket: null,
  refreshTimer: null,
};

const $ = (selector) => document.querySelector(selector);

/** Build an element. `on*` props are listeners, `text` is its text, the rest attributes. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'text') node.textContent = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? '' : value);
  }
  node.append(...children);
  return node;
}

function replace(parent, children, emptyText) {
  const list = children.length ? children : [el('li', { class: 'empty', text: emptyText })];
  parent.replaceChildren(...list);
}

/** Call the API. Returns parsed JSON (or text), or the Response with `raw`. */
async function api(path, { method = 'GET', body, raw = false } = {}) {
  const headers = { Authorization: `Bearer ${state.token}` };
  if (body !== undefined && typeof body !== 'string') {
    body = JSON.stringify(body);
    headers['Content-Type'] = 'application/json';
  }
  const response = await fetch(path, { method, headers, body });
  if (response.status === 401) {
    signOut('This device is not paired any more.');
    throw new Error('not paired');
  }
  if (raw && response.ok) return response;
  const text = await response.text();
  let data = text;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    /* not JSON: keep the text */
  }
  if (!response.ok) {
    const said = data && data.error ? data.error.message || data.error : null;
    throw new Error(typeof said === 'string' ? said : `the machine answered ${response.status}`);
  }
  return data;
}

/** Whether this device's token allows a kind of request. */
const can = (scope) => state.scopes.includes(scope) || state.scopes.includes('admin');

const megabytes = (bytes) => `${(bytes / 1048576).toFixed(1)} MB`;

function duration(seconds) {
  if (seconds < 90) return `${seconds} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  if (seconds < 172800) return `${Math.round(seconds / 3600)} h`;
  return `${Math.round(seconds / 86400)} days`;
}

// --- Pairing ---------------------------------------------------------------

function signOut(reason) {
  state.token = '';
  localStorage.removeItem(TOKEN_KEY);
  if (state.socket) state.socket.close();
  // Nothing of the old session stays on the page.
  state.view = 'chat';
  state.events = [];
  clearChat();
  for (const list of document.querySelectorAll('.rows, #status')) list.replaceChildren();
  $('#tabs').hidden = true;
  for (const view of document.querySelectorAll('main > section')) view.hidden = true;
  $('#view-pair').hidden = false;
  $('#pair-error').textContent = reason || '';
  $('#link').textContent = 'offline';
  $('#link').className = '';
}

/** Exchange the one-time code from the QR link for this device's token. */
async function redeem(code) {
  const response = await fetch('/v1/pair', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  const reply = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(reply.error || `the machine answered ${response.status}`);
  return reply.token;
}

async function start() {
  const code = /[#&]pair=([0-9a-f]+)/.exec(location.hash);
  if (code) {
    // The code works once; take it out of the address bar and the history.
    history.replaceState(null, '', location.pathname);
    try {
      state.token = await redeem(code[1]);
      localStorage.setItem(TOKEN_KEY, state.token);
    } catch (error) {
      if (!state.token) return signOut(`Pairing failed: ${error.message}. Run "aether pair" again.`);
    }
  }
  if (!state.token) return signOut('');
  try {
    await enter();
  } catch (error) {
    if (state.token) signOut(`Cannot reach the machine: ${error.message}`);
  }
}

async function enter() {
  const status = await api('/v1/status');
  state.scopes = status.token ? status.token.scopes : ['admin'];
  $('#host').textContent = `${status.hostname} · ${status.version}`;
  $('#run-agent').hidden = !can('admin');
  $('#view-pair').hidden = true;
  $('#tabs').hidden = false;
  connectEvents(Math.max(0, status.events.last_seq - 50));
  show(state.view);
}

// --- Views -----------------------------------------------------------------

const refreshers = {
  chat: refreshTargets,
  agents: refreshAgents,
  store: refreshNamespaces,
  system: refreshSystem,
};

function show(view) {
  state.view = view;
  for (const section of document.querySelectorAll('main > section')) {
    section.hidden = section.id !== `view-${view}`;
  }
  for (const tab of document.querySelectorAll('#tabs button')) {
    if (tab.dataset.view === view) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  }
  refreshers[view]().catch(() => {});
}

function view(title, text) {
  $('#viewer-title').textContent = title;
  $('#viewer-text').textContent = text;
  $('#viewer').showModal();
}

/** A request this token may not make leaves its part of the page empty. */
async function optional(path) {
  try {
    return await api(path);
  } catch {
    return null;
  }
}

/** Whether a configured model produces embeddings, not chat replies. */
const embeds = (inference, model) => Boolean((inference.models[model] || {}).embedding);

// --- Chat ------------------------------------------------------------------

async function refreshTargets() {
  const select = $('#chat-target');
  const chosen = select.value;
  const [inference, services] = await Promise.all([
    can('models') ? optional('/v1/inference') : null,
    can('agents.run') ? optional('/v1/services') : null,
  ]);
  const options = [];
  for (const [alias, chain] of Object.entries(inference ? inference.aliases : {})) {
    if (!embeds(inference, chain[0])) {
      options.push(el('option', { value: `model:${alias}`, text: `model: ${alias}` }));
    }
  }
  for (const service of services ? services.services : []) {
    options.push(el('option', { value: `service:${service.name}`, text: `agent: ${service.name}` }));
  }
  if (!options.length) options.push(el('option', { value: '', text: 'nothing to talk to yet' }));
  select.replaceChildren(...options);
  if ([...select.options].some((option) => option.value === chosen)) select.value = chosen;
  $('#chat-send').disabled = !select.value;
}

function bubble(kind, text) {
  const node = el('div', { class: `bubble ${kind}`, text });
  const log = $('#chat-log');
  log.append(node);
  log.scrollTop = log.scrollHeight;
  return node;
}

/** Ask a model, showing the answer as it arrives. Returns the full answer. */
async function askModel(model, node) {
  const response = await api('/v1/chat/completions', {
    method: 'POST',
    body: { model, messages: state.messages, stream: true },
    raw: true,
  });
  if (!(response.headers.get('content-type') || '').includes('text/event-stream')) {
    const reply = await response.json();
    return reply.choices[0].message.content || '';
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let [pending, answer] = ['', ''];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    const lines = pending.split('\n');
    pending = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data:') || line.includes('[DONE]')) continue;
      const chunk = JSON.parse(line.slice(5));
      if (chunk.error) throw new Error(chunk.error.message || 'the model failed');
      const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
      if (delta && delta.content) {
        answer += delta.content;
        node.textContent = answer;
        node.classList.remove('pending');
        $('#chat-log').scrollTop = $('#chat-log').scrollHeight;
      }
    }
  }
  return answer;
}

/** Give a service a task and wait for its result. */
async function askService(name, input) {
  let task = await api(`/v1/services/${encodeURIComponent(name)}/tasks`, {
    method: 'POST',
    body: { input, wait_s: 25 },
  });
  while (!['completed', 'failed', 'canceled'].includes(task.state)) {
    task = await api(`/v1/tasks/${encodeURIComponent(task.id)}?wait_s=25`);
  }
  if (task.state !== 'completed') throw new Error(task.output || `the task was ${task.state}`);
  return task.output;
}

async function sendChat(event) {
  event.preventDefault();
  const input = $('#chat-input');
  const text = input.value.trim();
  const [kind, name] = $('#chat-target').value.split(/:(.*)/);
  if (!text || !name) return;
  input.value = '';
  $('#chat-send').disabled = true;
  bubble('user', text);
  const node = bubble('reply pending', '…');
  try {
    let answer;
    if (kind === 'model') {
      state.messages.push({ role: 'user', content: text });
      answer = await askModel(name, node);
      state.messages.push({ role: 'assistant', content: answer });
    } else {
      answer = await askService(name, text);
    }
    node.textContent = answer || '(no text)';
    node.classList.remove('pending');
  } catch (error) {
    if (kind === 'model') state.messages.pop();
    node.textContent = error.message;
    node.className = 'bubble reply failed';
  }
  $('#chat-send').disabled = false;
  input.focus();
}

function clearChat() {
  state.messages = [];
  $('#chat-log').replaceChildren();
}

// --- Agents ----------------------------------------------------------------

function describeAgent(agent) {
  if (agent.state !== 'exited') return agent.state;
  return agent.reason === 'exited' ? 'finished' : agent.reason;
}

async function showLogs(name) {
  try {
    const response = await api(`/v1/agents/${encodeURIComponent(name)}/logs`, { raw: true });
    view(`Output of ${name}`, (await response.text()) || '(nothing yet)');
  } catch (error) {
    view(`Output of ${name}`, error.message);
  }
}

async function stopAgent(name, button) {
  button.disabled = true;
  try {
    await api(`/v1/agents/${encodeURIComponent(name)}`, { method: 'DELETE' });
  } catch (error) {
    view(`Stopping ${name}`, error.message);
  }
  await refreshAgents();
}

async function refreshAgents() {
  const [agents, services] = await Promise.all([optional('/v1/agents'), optional('/v1/services')]);
  const ask = async (name) => {
    state.view = 'chat';
    await refreshTargets();
    $('#chat-target').value = `service:${name}`;
    clearChat();
    show('chat');
    $('#chat-input').focus();
  };
  replace(
    $('#service-list'),
    (services ? services.services : []).map((service) => {
      const row = el('li', {},
        el('span', { class: 'grow' },
          el('span', { class: 'name', text: service.name }),
          el('span', { class: 'detail', text: service.description || 'no description' })));
      if (can('agents.run')) {
        row.append(el('button', { class: 'plain', text: 'Ask', onclick: () => ask(service.name) }));
      }
      return row;
    }),
    'No services. Install one on the machine with "aether service install".');
  replace(
    $('#agent-list'),
    (agents ? agents.agents : []).map((agent) => {
      const state = describeAgent(agent);
      const memory = megabytes(agent.stats.memory_peak_bytes || agent.stats.memory_bytes || 0);
      const row = el('li', { 'data-agent': agent.name },
        el('span', { class: 'grow' },
          el('span', { class: 'name', text: agent.name }),
          el('span', { class: 'detail', text: `${memory} peak · started in ${agent.spawn_ms} ms` })),
        el('span', { class: `state ${state}`, text: state }),
        el('button', { class: 'plain', text: 'Output', onclick: () => showLogs(agent.name) }));
      if (agent.state !== 'exited' && can('admin')) {
        row.append(el('button', {
          class: 'danger',
          text: 'Stop',
          onclick: (event) => stopAgent(agent.name, event.currentTarget),
        }));
      }
      return row;
    }),
    'No agents have run since the machine started.');
}

async function runAgent(event) {
  event.preventDefault();
  const result = $('#run-result');
  result.className = '';
  try {
    const agent = await api('/v1/agents', { method: 'POST', body: $('#run-manifest').value });
    result.textContent = `Started ${agent.name}.`;
  } catch (error) {
    result.textContent = error.message;
    result.className = 'error';
  }
  await refreshAgents();
}

// --- Store -----------------------------------------------------------------

const entryPath = (ns, path) =>
  `/v1/store/entries/${encodeURIComponent(ns)}/${path.split('/').map(encodeURIComponent).join('/')}`;

async function showEntry(ns, path) {
  try {
    const response = await api(entryPath(ns, path), { raw: true });
    view(`${ns}/${path}`, await response.text());
  } catch (error) {
    view(`${ns}/${path}`, error.message);
  }
}

async function search(event) {
  event.preventDefault();
  const note = $('#search-note');
  note.className = '';
  note.textContent = 'Searching…';
  try {
    const reply = await api('/v1/store/search', {
      method: 'POST',
      body: { query: $('#search-query').value, limit: 10 },
    });
    note.textContent = `${reply.results.length} closest entries (model ${reply.model})`;
    replace(
      $('#search-results'),
      reply.results.map((result) =>
        el('li', {},
          el('span', { class: 'grow' },
            el('span', { class: 'name', text: `${result.ns}/${result.path}` }),
            el('span', { class: 'detail', text: result.text })),
          el('span', { class: 'state', text: result.score.toFixed(2) }),
          el('button', {
            class: 'plain',
            text: 'Open',
            onclick: () => showEntry(result.ns, result.path),
          }))),
      'Nothing is stored yet.');
  } catch (error) {
    note.textContent = error.message;
    note.className = 'error';
    $('#search-results').replaceChildren();
  }
}

async function refreshNamespaces() {
  const store = await optional('/v1/store');
  replace(
    $('#namespace-list'),
    (store ? store.namespaces : []).map((space) =>
      el('li', {},
        el('span', { class: 'grow name', text: space.name }),
        el('span', { class: 'detail', text: `${space.entries} entries · ${megabytes(space.bytes)}` }))),
    store ? 'The store is empty.' : 'This token cannot list namespaces.');
}

// --- System ----------------------------------------------------------------

async function setAlias(alias, model, select) {
  select.disabled = true;
  try {
    await api(`/v1/inference/aliases/${encodeURIComponent(alias)}`, {
      method: 'PUT',
      body: { models: [model] },
    });
  } catch (error) {
    view(`Switching ${alias}`, error.message);
  }
  await refreshSystem();
}

async function refreshSystem() {
  const [status, inference] = await Promise.all([api('/v1/status'), optional('/v1/inference')]);
  const facts = [
    ['Host', status.hostname],
    ['Version', status.version],
    ['Up', duration(status.uptime_s)],
    ['Control plane memory', megabytes(status.rss_kb * 1024)],
    ['Agents running', `${status.agents.running} of ${status.agents.known} known`],
    ['Certificate (SHA-256)', status.tls_fingerprint_sha256],
  ];
  $('#status').replaceChildren(
    ...facts.flatMap(([name, value]) => [el('dt', { text: name }), el('dd', { text: String(value) })]));

  const aliases = inference ? Object.entries(inference.aliases || {}) : [];
  replace(
    $('#alias-list'),
    aliases.map(([alias, chain]) => {
      // An alias can be pointed at models of its own kind only.
      const kind = embeds(inference, chain[0]);
      const models = Object.keys(inference.models).filter((model) => embeds(inference, model) === kind);
      const select = el('select', { 'aria-label': `Model for ${alias}`, 'data-alias': alias, disabled: !can('admin') },
        ...models.map((model) => el('option', { value: model, text: model, selected: model === chain[0] })));
      select.addEventListener('change', () => setAlias(alias, select.value, select));
      const fallbacks = chain.length > 1 ? `then ${chain.slice(1).join(', ')}` : 'no fallback';
      return el('li', {},
        el('span', { class: 'grow' },
          el('span', { class: 'name', text: alias }),
          el('span', { class: 'detail', text: fallbacks })),
        select);
    }),
    inference ? 'No model aliases are configured.' : 'This token cannot see the models.');
  renderEvents();
}

function renderEvents() {
  if (state.view !== 'system') return;
  replace(
    $('#event-list'),
    state.events.slice(-60).reverse().map((event) => {
      const time = new Date(event.ts_ms).toLocaleTimeString();
      const who = event.agent ? ` ${event.agent}` : '';
      return el('li', { text: `${time}  ${event.kind}${who}` });
    }),
    'No events yet.');
}

// --- Live events -----------------------------------------------------------

function connectEvents(after) {
  if (!state.token) return;
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const token = encodeURIComponent(state.token);
  const socket = new WebSocket(`${scheme}://${location.host}/v1/events/stream?after=${after}&token=${token}`);
  state.socket = socket;
  let last = after;
  socket.onopen = () => {
    $('#link').textContent = 'live';
    $('#link').className = 'live';
  };
  socket.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (!event.seq) return; // a note that events were missed
    last = event.seq;
    state.events.push(event);
    if (state.events.length > MAX_EVENTS) state.events.splice(0, state.events.length - MAX_EVENTS);
    // Refresh what the event may have changed, at most twice a second.
    if (!state.refreshTimer) {
      state.refreshTimer = setTimeout(() => {
        state.refreshTimer = null;
        if (state.view === 'agents') refreshAgents().catch(() => {});
        renderEvents();
      }, 500);
    }
  };
  socket.onclose = () => {
    $('#link').textContent = 'offline';
    $('#link').className = '';
    if (state.socket === socket && state.token) setTimeout(() => connectEvents(last), 3000);
  };
}

// --- Wiring ----------------------------------------------------------------

$('#pair-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  state.token = $('#pair-token').value.trim();
  try {
    await enter();
    localStorage.setItem(TOKEN_KEY, state.token);
    $('#pair-token').value = '';
  } catch (error) {
    signOut(error.message === 'not paired' ? 'That token is not valid.' : error.message);
  }
});
$('#tabs').addEventListener('click', (event) => {
  if (event.target.dataset.view) show(event.target.dataset.view);
});
$('#chat-form').addEventListener('submit', sendChat);
$('#chat-clear').addEventListener('click', clearChat);
$('#chat-target').addEventListener('change', clearChat);
$('#chat-input').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    $('#chat-form').requestSubmit();
  }
});
$('#run-form').addEventListener('submit', runAgent);
$('#search-form').addEventListener('submit', search);
$('#sign-out').addEventListener('click', () => signOut(''));
// A pairing link opened in a tab that already shows the app.
window.addEventListener('hashchange', () => {
  if (location.hash.includes('pair=')) start();
});

start();
