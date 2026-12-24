// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import { $, ask, call, el, notice, size } from './common.js';
import * as scheduler from './scheduler.js';

const embedded = new URLSearchParams(location.search).has('embedded');
const KEYS = ['job', 'from', 'to', 'unread', 'pinned', 'q', 'sort', 'order', 'page', 'id', 'tab', 'scheduled'];
let state = {}, data = null, item = null, listRequest = 0, itemRequest = 0;
const selected = new Set();

function theme() {
  let dark = matchMedia('(prefers-color-scheme: dark)').matches;
  if (embedded) try { dark = parent.document.body.classList.contains('dark') || parent.document.documentElement.classList.contains('dark'); } catch { /* another origin: the system's choice */ }
  const value = dark ? 'dark' : 'light';
  if (document.documentElement.dataset.theme === value) return;
  document.documentElement.dataset.theme = value;
  if (item) renderReader();
}

function readAddress() {
  const query = new URLSearchParams(location.search);
  state = Object.fromEntries(KEYS.map(key => [key, query.get(key) || '']));
}

function writeAddress(push) {
  const query = new URLSearchParams(KEYS.filter(key => state[key]).map(key => [key, state[key]]));
  if (embedded) query.set('embedded', '1');
  const address = `${location.pathname}?${query}`;
  if (address !== location.pathname + location.search) history[push ? 'pushState' : 'replaceState'](null, '', address);
}

function filterQuery() {
  const query = new URLSearchParams();
  for (const key of ['job', 'unread', 'pinned', 'q', 'sort', 'order']) if (state[key]) query.set(key, state[key]);
  const day = (value, add) => { const [y, m, d] = value.split('-').map(Number); return new Date(y, m - 1, d + add).getTime() / 1000; };
  if (state.from) query.set('since', day(state.from, 0));
  if (state.to) query.set('until', day(state.to, 1));
  return query;
}

const when = seconds => new Date(seconds * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
const filtered = () => ['job', 'from', 'to', 'unread', 'pinned', 'q'].some(key => state[key]);

async function load() {
  const request = ++listRequest, query = filterQuery();
  if (state.page) query.set('page', state.page);
  try {
    const result = await call(`api/list?${query}`);
    if (request !== listRequest) return;
    data = result;
    for (const id of selected) if (!data.items.some(row => row.id === id)) selected.delete(id);
    renderList();
  } catch (error) { notice(error.message); }
}

function renderList() {
  const job = $('job');
  job.replaceChildren(el('option', { value: '', textContent: 'All Sources' }), el('option', { value: 'chat', textContent: 'From Chat' }),
    ...data.jobs.map(source => el('option', { value: source.id, textContent: source.deleted ? `${source.name} (Deleted)` : source.name })));
  job.value = state.job;
  $('sort').value = `${state.sort || 'date'} ${state.order || 'desc'}`;
  $('from').value = state.from;
  $('to').value = state.to;
  if (document.activeElement !== $('q')) $('q').value = state.q;
  for (const key of ['unread', 'pinned']) $(key).setAttribute('aria-pressed', String(!!state[key]));
  $('clear').hidden = !filtered();
  $('list').replaceChildren(...data.items.map(row => {
    const check = el('input', { type: 'checkbox', checked: selected.has(row.id), ariaLabel: `Select ${row.title}` });
    check.onchange = () => { check.checked ? selected.add(row.id) : selected.delete(row.id); renderBulk(); };
    const button = el('button', { type: 'button', className: 'row' }, el('strong', { textContent: row.title }), el('p', { textContent: row.summary }),
      el('small', {}, el('span', { textContent: when(row.created_at) }), el('span', { textContent: row.job_name || 'From Chat' }),
        row.attachments ? el('span', { textContent: `${row.attachments} ${row.attachments === 1 ? 'Attachment' : 'Attachments'}` }) : null, row.pinned ? el('span', { textContent: 'Pinned' }) : null));
    button.onclick = () => open(row.id);
    const line = el('li', { className: row.read_at ? '' : 'unread' }, check, button);
    if (row.id === state.id) line.setAttribute('aria-current', 'true');
    return line;
  }));
  if (!data.items.length) $('list').append(el('div', { className: 'empty', textContent: filtered() ? 'Nothing matches these filters.' : 'Nothing published yet. Ask Deepy Prime to publish a report, or create a job in the Scheduler tab.' }));
  const go = step => { state.page = String(data.page + step); writeAddress(true); load(); };
  $('pages').replaceChildren(el('button', { type: 'button', textContent: 'Previous', disabled: data.page <= 1, onclick: () => go(-1) }),
    el('span', { textContent: `${data.total} ${data.total === 1 ? 'Publication' : 'Publications'} - Page ${data.page} of ${data.pages}` }),
    el('button', { type: 'button', textContent: 'Next', disabled: data.page >= data.pages, onclick: () => go(1) }));
  renderBulk();
}

function renderBulk() {
  const ids = [...selected], action = (label, run, className = '') => el('button', { type: 'button', textContent: label, className, onclick: run });
  $('bulk').hidden = !ids.length;
  $('bulk').replaceChildren(el('span', { textContent: `${ids.length} Selected` }), action('Mark Read', () => mark(ids, { read: true })), action('Mark Unread', () => mark(ids, { read: false })),
    action('Pin', () => mark(ids, { pinned: true })), action('Unpin', () => mark(ids, { pinned: false })), action('Delete', () => remove(ids), 'danger'));
}

async function mark(ids, values) {
  try {
    await call('api/mark', { ids, ...values });
    if (item && ids.includes(item.id)) {
      if ('read' in values) item.read_at = values.read ? 1 : null;
      if ('pinned' in values) item.pinned = values.pinned ? 1 : 0;
      renderBar();
    }
    await load();
  } catch (error) { notice(error.message); }
}

async function remove(ids) {
  if (!await ask(ids.length === 1 ? 'Delete this publication?' : `Delete ${ids.length} publications?`, 'The document, its PDF and its attachments are deleted. This cannot be undone. Your gallery is not changed.', [['Delete', 'yes']])) return;
  try {
    await call('api/delete', { ids });
    ids.forEach(id => selected.delete(id));
    if (ids.includes(state.id)) { state.id = ''; writeAddress(false); show(); }
    await load();
  } catch (error) { notice(error.message); }
}

// The whole page goes full screen, without its tabs and list: messages and questions stay visible.
const leaveFull = () => document.fullscreenElement && document.exitFullscreen();
function drawFull() {
  const button = $('full'), on = !!document.fullscreenElement;
  if (!button) return;
  button.title = button.ariaLabel = on ? 'Exit Full Screen' : 'Full Screen';
  button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${on ? 'M8 3v5H3m13-5v5h5M3 16h5v5m13-5h-5v5' : 'M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5'}"/></svg>`;
}
document.addEventListener('fullscreenchange', drawFull);

function open(id) {
  Object.assign(state, { id, tab: '' });
  writeAddress(true);
  showTab();
  show();
}

function showTab() {
  const jobs = state.tab === 'scheduler';
  $('app').hidden = jobs;
  $('scheduler').hidden = !jobs;
  for (const [id, chosen] of [['tab-library', !jobs], ['tab-scheduler', jobs]]) $(id).setAttribute('aria-selected', String(chosen));
  if (jobs) { leaveFull(); scheduler.refresh(); }
}

async function show() {
  const request = ++itemRequest;
  $('app').classList.toggle('open', !!state.id);
  document.querySelectorAll('#list li').forEach((line, index) => line.toggleAttribute('aria-current', false) || data?.items[index]?.id === state.id && line.setAttribute('aria-current', 'true'));
  if (!state.id) {
    item = null;
    leaveFull();
    $('reader').replaceChildren(el('div', { className: 'empty', textContent: 'Select a publication to read it.' }));
    return;
  }
  try {
    const result = await call(`api/item/${encodeURIComponent(state.id)}?${filterQuery()}`);
    if (request !== itemRequest) return;
    item = result;
    renderReader();
    if (!item.read_at) mark([item.id], { read: true });
  } catch (error) {
    if (request !== itemRequest) return;
    item = null;
    leaveFull();
    $('reader').replaceChildren(el('div', { className: 'empty' }, el('p', { textContent: error.message }), el('button', { type: 'button', className: 'back', textContent: 'Back to the List', onclick: () => open('') })));
  }
}

function renderReader() {
  const base = `doc/${item.id}/`;
  const frame = el('iframe', { title: item.title });
  frame.setAttribute('sandbox', 'allow-same-origin allow-popups allow-popups-to-escape-sandbox');
  frame.src = `${base}?theme=${document.documentElement.dataset.theme}`;
  const files = el('div', { className: 'files' }, ...item.files.map(file => el('a', { href: `${base}files/${encodeURIComponent(file.name)}?download=1`, download: file.name }, file.name, el('small', { textContent: size(file.size) }))));
  $('reader').replaceChildren(el('div', { className: 'bar', id: 'bar' }), frame, ...(item.files.length ? [files] : []));
  renderBar();
}

function renderBar() {
  const button = (label, onclick, options = {}) => el('button', { type: 'button', textContent: label, onclick, ...options });
  const pdf = el('button', { type: 'button', textContent: 'Download PDF', disabled: !!data?.no_pdf, title: data?.no_pdf || '' });
  pdf.onclick = async () => {  // made on the first request: a failure is told here, not in a downloaded file
    pdf.disabled = true;
    try {
      const response = await fetch(`pdf/${item.id}`);
      if (!response.ok) throw new Error((await response.json()).detail);
      const link = el('a', { href: URL.createObjectURL(await response.blob()), download: `${item.title.replace(/[<>:"/\\|?*]/g, '_')}.pdf` });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } catch (error) { notice(error.message); }
    pdf.disabled = false;
  };
  $('bar').replaceChildren(button('Back', () => open(''), { className: 'back' }), button('Previous', () => open(item.previous), { disabled: !item.previous }), button('Next', () => open(item.next), { disabled: !item.next }),
    el('span', { className: 'space' }), document.fullscreenEnabled ? button('', () => leaveFull() || document.documentElement.requestFullscreen(), { id: 'full' }) : null, pdf, el('a', { href: `zip/${item.id}`, textContent: 'Download All' }),
    data?.own_pc ? button('Open Folder', () => call(`api/folder/${item.id}`, {}).catch(error => notice(error.message))) : null,
    button(item.pinned ? 'Unpin' : 'Pin', () => mark([item.id], { pinned: !item.pinned })), button(item.read_at ? 'Mark Unread' : 'Mark Read', () => mark([item.id], { read: !item.read_at })),
    button('Delete', () => remove([item.id]), { className: 'danger' }));
  drawFull();
}

function filter(values, push = true) {
  Object.assign(state, values, { page: '' });
  selected.clear();
  writeAddress(push);
  load().then(() => item && show());
}

let typing = 0;
$('q').oninput = () => { clearTimeout(typing); typing = setTimeout(() => filter({ q: $('q').value.trim() }, false), 250); };
$('job').onchange = () => filter({ job: $('job').value });
$('sort').onchange = () => { const [sort, order] = $('sort').value.split(' '); filter({ sort, order }); };
for (const key of ['from', 'to']) $(key).onchange = () => filter({ [key]: $(key).value });
for (const key of ['unread', 'pinned']) $(key).onclick = () => filter({ [key]: state[key] ? '' : '1' });
$('clear').onclick = () => { $('q').value = ''; filter({ job: '', from: '', to: '', unread: '', pinned: '', q: '' }); };

for (const [id, tab] of [['tab-library', ''], ['tab-scheduler', 'scheduler']]) $(id).onclick = () => { if (state.tab !== tab) { state.tab = tab; writeAddress(true); showTab(); } };
scheduler.start({ selected: () => state.scheduled, select: id => { state.scheduled = id; writeAddress(true); }, read: open });

const refresh = () => { theme(); load(); scheduler.changed(); };
window.addEventListener('popstate', () => { readAddress(); $('q').value = state.q; showTab(); load(); show(); });
window.addEventListener('focus', refresh);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme);
window.addEventListener('message', event => {  // from WanGP's page: the tab is shown, or something was published, read or deleted elsewhere
  if (event.origin !== location.origin) return;
  if (event.data?.wangpWebView === 'shown' || 'wangpPublications' in (event.data || {})) refresh();
  if ('wangpScheduler' in (event.data || {})) scheduler.changed(event.data.wangpScheduler);
  if (typeof event.data?.wangpPublication === 'string') open(event.data.wangpPublication);
});

// Opened at its own address, the page hears WanGP's events itself.
function listen() {
  const address = new URL('../deepy_api/events?after=0&instance=publications', location.href);
  address.protocol = address.protocol.replace('http', 'ws');
  const socket = new WebSocket(address);
  let first = true;
  socket.onmessage = event => {
    const { type, data } = JSON.parse(event.data);
    if (type === 'publications' || type === 'snapshot' && !first) refresh();
    if (type === 'scheduler') scheduler.changed(data);
    first = false;
  };
  socket.onclose = () => setTimeout(() => document.hidden ? document.addEventListener('visibilitychange', listen, { once: true }) : listen(), 5000);
}

readAddress();
theme();
showTab();
if (!embedded) listen();
await load();
show();
