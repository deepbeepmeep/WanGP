// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import { $, ask, call, el, notice, size } from './common.js';
import { activityBar, pageVisible, setActivity } from './activity_bar.js';

const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], OWN_ZONE = Intl.DateTimeFormat().resolvedOptions().timeZone;
const ALLOWED = { web: 'Web Search and Pages', python: 'Python', generation: 'Generate Media', folders: 'Your Configured Folders', mcp: 'External MCP Servers' };
const STARTS = {
  idle: 'The run waits until nothing is generated or queued, and 5 minutes after your last message or generation.',
  between: 'The queue stops for the run once its current entry ends, with all its windows and outputs, then goes on.',
  interrupt: 'The generation is suspended during the run, then goes on. For short jobs that do not generate media.',
};
const form = $('job-form'), fields = form.elements;
let host = null, list = null, job = null, shown = '', listShown = '', talkOpen = false;
let editing = null;  // {id, source, documents: [{name, size, file}], before}: the form is open
let requests = 0, previews = 0, typing = 0;
let activity = null, bar = null;  // what the run at work is doing, and where it is shown
const followed = new Map();  // run: its job. Started here with Run Now: its publication opens when it ends

const date = (seconds, zone) => new Date(seconds * 1000).toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: zone });
const foreign = zone => date(Date.now() / 1000, zone) === date(Date.now() / 1000, OWN_ZONE) ? '' : ` (${zone})`;
const button = (textContent, onclick, options = {}) => el('button', { type: 'button', textContent, onclick, ...options });
const attempt = action => action().catch(error => notice(error.message));

function status(row) {
  if (row.id === list.running) return 'Running';
  if (row.waiting) return `Waiting for Deepy${row.enabled ? '' : ' - Disabled'}`;
  return row.enabled ? row.on_demand ? 'On Demand' : row.next_due ? 'Enabled' : 'No Date Left' : row.failed ? 'Disabled After 5 Failures' : 'Disabled';
}

function result(run) {
  if (run.publication) return [`${run.label}: `, button(run.title, () => host.read(run.publication), { className: 'link' })];
  return [run.reason ? `${run.label}: ${run.reason}` : run.label];
}

export function start(callbacks) {
  host = callbacks;
  $('zones').append(...Intl.supportedValuesOf('timeZone').map(value => el('option', { value })));
  $('weekdays').append(...DAYS.map((text, index) => el('label', { className: 'tick' }, el('input', { type: 'checkbox', name: 'weekdays', value: index }), text)));
}

// WanGP tells what the run at work is doing (status), or that the jobs have changed.
export function changed(status) {
  if (status) {
    activity = status;
    if (bar && status.job === job.id) setActivity(bar, status);
    return;
  }
  if (!$('scheduler').hidden) refresh();
  if (pageVisible()) follow();  // else when the page is shown: opening a publication marks it as read
}

async function follow() {
  let ended = null;
  for (const [run, id] of followed) {
    const found = (await call(`api/jobs/${id}`).catch(() => null))?.runs.find(row => row.id === run);
    if (found && !['waiting', 'running', 'interrupted'].includes(found.status) && followed.delete(run) && found.publication) ended = found;
  }
  if (ended && editing) notice(`${ended.title} is published. It is in the Publications tab.`);
  else if (ended) host.read(ended.publication);  // the last one: the others stay unread
}

async function runNow(id) {
  followed.set((await call(`api/jobs/${id}/run`, {})).run, id);
  changed();
}

// Reads the jobs and the selected one again. Something being filled in stays as it is.
export async function refresh() {
  const request = ++requests, before = activity;
  try {
    const { activity: current, ...jobs } = await call('api/jobs');
    if (activity === before) activity = current;  // else a newer one came meanwhile
    const wanted = host.selected() || (matchMedia('(min-width: 801px)').matches ? jobs.jobs[0]?.id : '');
    const found = jobs.jobs.some(row => row.id === wanted) ? await call(`api/jobs/${wanted}`) : null;
    const talk = found && talkOpen ? await call(`api/jobs/${wanted}/talk`) : null;
    if (request !== requests) return;
    list = jobs;
    job = found && { ...found, talk };
    $('scheduler').classList.toggle('open', !!editing || !!host.selected());
    renderList();
    if (!editing) renderJob();
  } catch (error) { if (request === requests) notice(error.message); }
}

function renderList() {
  const value = JSON.stringify([list, job?.id]);
  if (value === listShown) return;
  listShown = value;
  $('new-job').hidden = list.locked;
  $('jobs-notice').textContent = list.notice;
  $('jobs-notice').hidden = !list.notice;
  $('jobs').replaceChildren(...list.jobs.map(row => {
    const state = status(row);
    const line = el('li', {}, button('', () => attempt(() => choose(row.id)), { className: 'row' }));
    line.firstChild.append(el('strong', { textContent: row.name }), el('p', { textContent: row.schedule + foreign(row.time_zone) }),
      el('small', {}, el('span', { textContent: state, className: /^(Running|Waiting)/.test(state) ? 'busy' : '' }), row.next_due ? el('span', { textContent: `Next: ${date(row.next_due, row.time_zone)}` }) : null));
    if (row.id === job?.id) line.setAttribute('aria-current', 'true');
    return line;
  }));
  if (!list.jobs.length) $('jobs').append(el('div', { className: 'empty', textContent: list.locked ? 'No jobs.' : 'No jobs yet. Choose New Job to create one.' }));
}

async function choose(id) {
  if (!await closeForm()) return;
  host.select(id);
  await refresh();
}

function renderJob() {
  const value = JSON.stringify([list, job]);
  form.hidden = true;
  $('job-view').hidden = false;
  if (value === shown) return;
  shown = value;
  if (!job) {
    $('job-view').replaceChildren(el('div', { className: 'empty' }, el('p', { textContent: 'A job is a request Deepy Prime carries out on its own at the times you choose: a daily digest, a weekly review of your outputs, a document from files you give it. Each run ends with a document in Publications.' }),
      el('p', { textContent: 'WanGP must be running. A run starts when Deepy is free, and gives way as soon as you write to Deepy: it goes on later from where it stopped.' }), button('Back', () => host.select('') || refresh(), { className: 'back' })));
    return;
  }
  const { definition, id, name } = job, running = id === list.running, off = { disabled: list.locked }, zone = job.time_zone;
  const send = (action, message = '') => attempt(async () => { await call(`api/jobs/${id}/${action}`, {}); if (message) notice(message); await refresh(); });
  const waiting = job.runs.find(run => ['waiting', 'interrupted'].includes(run.status));
  const state = running ? `Running since ${date(job.last_run.started_at, zone)}.` : waiting ? `Waiting for Deepy. ${waiting.waits}.` : `${status(job)}.`;
  const remove = async () => {
    const choice = await ask(`Delete ${name}?`, 'The job, its documents, notes and conversation are deleted. This cannot be undone. Its publications can stay in the library.', [['Delete Job Only', 'delete'], ['Delete Job and Publications', 'delete_all']]);
    if (!choice) return;
    await call(`api/jobs/${id}/${choice}`, {});
    host.select('');
    notice(`${name} deleted.`);
    await refresh();
  };
  const clear = async (what, effect) => { if (await ask(`Clear ${what}?`, `${effect} This cannot be undone.`, [[`Clear ${what}`, 'yes']])) await send(`clear_${what.toLowerCase()}`, `${what} of ${name} cleared.`); };
  const facts = [['Status', state], ['Schedule', job.schedule + foreign(zone)], ['Next Run', job.next_due ? date(job.next_due, zone) : 'None'],
    ['Deepy May Use', definition.allow.map(key => ALLOWED[key]).join(', ') || 'Nothing More Than Its Documents'], ['Documents', job.documents.map(file => file.name).join(', ')]];
  const enabled = el('label', { className: 'switch', title: 'A disabled job skips its dates. Run Now still works.' }, el('input', { type: 'checkbox', role: 'switch', checked: job.enabled, ...off, onchange: async event => {
    await send(event.target.checked ? 'enable' : 'disable');
    shown = '';
    if (!editing) renderJob();
  } }), job.enabled ? 'Enabled' : 'Disabled');
  const talk = el('details', { open: talkOpen }, el('summary', { textContent: 'Last Conversation and Notes' }));
  talk.ontoggle = () => { if (talkOpen !== talk.open) { talkOpen = talk.open; refresh(); } };
  if (job.talk) talk.append(el('h4', { textContent: 'Last Conversation' }), el('pre', { id: 'talk', textContent: job.talk.conversation || 'No conversation yet.' }), el('h4', { textContent: 'Notes Deepy Keeps From One Run to the Next' }), el('pre', { id: 'notes', textContent: job.talk.notes || 'No notes yet.' }),
    el('div', { className: 'filters' }, button('Clear Conversation', () => attempt(() => clear('Conversation', `The next run of ${name} starts a new conversation.`)), off), button('Clear Notes', () => attempt(() => clear('Notes', `Deepy forgets what it noted for ${name}.`)), off)));
  bar = running ? activityBar(activity) : null;
  $('job-view').replaceChildren(el('div', { className: 'bar' }, button('Back', () => attempt(() => choose('')), { className: 'back' }),
    running ? button('Stop This Run', () => attempt(async () => { await call('api/jobs/stop', {}); notice('Stopping the run.'); }), { className: 'danger' }) : button('Run Now', () => attempt(() => runNow(id)), { className: 'primary', ...off, title: 'Start a run without waiting for its next date' }),
    button('Edit Job', () => openForm(`Edit ${name}`, id, job, name), off), button('Duplicate', () => openForm(`Copy of ${name}`, null, job, `${name.slice(0, 73)} (Copy)`), off), enabled,
    bar || el('span', { className: 'space' }), button('Delete', () => attempt(remove), { className: 'danger', ...off })),
  el('div', { className: 'body' }, el('h2', { textContent: name }), el('dl', {}, ...facts.filter(([, text]) => text).flatMap(([term, text]) => [el('dt', { textContent: term }), el('dd', { textContent: text })])), el('pre', { textContent: definition.prompt }),
    el('h3', { textContent: 'Run History' }), job.runs.length ? el('div', { className: 'scroll' }, el('table', { id: 'runs' }, el('thead', {}, el('tr', {}, ...['Due', 'Started', 'Duration', 'Result'].map(textContent => el('th', { textContent })))), el('tbody', {}, ...job.runs.map(run => {
      const seconds = run.started_at && run.finished_at ? Math.floor(run.finished_at - run.started_at) : null;
      return el('tr', {}, el('td', { textContent: date(run.due_at, zone) }), el('td', { textContent: run.started_at ? date(run.started_at, zone) : 'Not Started' }), el('td', { textContent: seconds === null ? '' : `${Math.floor(seconds / 60)} min ${seconds % 60} s` }), el('td', {}, ...result(run)));
    })))) : el('p', { className: 'note', textContent: 'No runs yet.' }), talk));
}

// The form

function openForm(title, id, source, name) {
  const { definition } = source, plan = definition.schedule, start = plan.start || nextMorning(), begin = new Date(`${start}Z`);
  form.reset();
  $('form-title').textContent = title;
  const values = { name, prompt: definition.prompt, unit: plan.unit, every: plan.every || 1, day: plan.day || begin.getUTCDate(), begin: start, until: plan.end || '', zone: plan.time_zone, low: plan.between?.[0] || '', high: plan.between?.[1] || '',
    busy: definition.start, missed: definition.missed, conversation: definition.conversation, minutes: definition.minutes, keep: definition.keep };
  for (const [key, value] of Object.entries(values)) fields[key].value = value;
  const weekdays = plan.weekdays || [(begin.getUTCDay() + 6) % 7];
  fields.weekdays.forEach(box => { box.checked = weekdays.includes(Number(box.value)); });
  fields.allow.forEach(box => { box.checked = definition.allow.includes(box.value); });
  fields.notify.forEach(box => { box.checked = !!definition.notify[box.value]; });
  $('notify').disabled = !list.notifications;
  $('notify-missing').hidden = list.notifications;
  editing = { id, source: source.id, documents: (source.documents || []).slice() };
  editing.before = snapshot();
  $('job-view').hidden = true;
  form.hidden = false;
  form.querySelector('.body').scrollTop = 0;
  $('scheduler').classList.add('open');
  renderDocuments();
  showSchedule();
  showAllowed();
  if (!name) fields.name.focus();
}

function nextMorning() {
  const begin = new Date();
  if (begin.getHours() >= 9) begin.setDate(begin.getDate() + 1);
  return `${[begin.getFullYear(), begin.getMonth() + 1, begin.getDate()].map(part => String(part).padStart(2, '0')).join('-')}T09:00`;
}

function newJob() {
  openForm('New Job', null, { id: null, definition: { prompt: '', schedule: { unit: 'days', every: 1, start: nextMorning(), time_zone: OWN_ZONE }, conversation: 'fresh', start: 'idle', missed: 'skip', allow: ['web', 'python'], minutes: 30, keep: 0, notify: {} } }, '');
}

const ticked = name => [...fields[name]].filter(box => box.checked).map(box => box.value);
const whole = name => Math.trunc(Number(fields[name].value)) || null;
const schedule = () => ({ unit: fields.unit.value, every: whole('every'), weekdays: ticked('weekdays').map(Number), day: whole('day'), start: fields.begin.value, end: fields.until.value || null, time_zone: fields.zone.value.trim(), between: fields.low.value || fields.high.value ? [fields.low.value, fields.high.value] : null });
const saved = () => ({ id: editing.id, source: editing.source, name: fields.name.value, keep: editing.documents.filter(file => !file.file).map(file => file.name),
  definition: { prompt: fields.prompt.value, schedule: schedule(), conversation: fields.conversation.value, start: fields.busy.value, missed: fields.missed.value, allow: ticked('allow'), minutes: whole('minutes'), keep: whole('keep'), notify: Object.fromEntries(ticked('notify').map(key => [key, true])) } });
const snapshot = () => JSON.stringify([saved(), editing.documents.length]);

// Whether the form is closed: changes are only dropped after a question.
async function closeForm() {
  if (editing && snapshot() !== editing.before && !await ask('Discard your changes?', 'What you changed in this job is not saved.', [['Discard Changes', 'yes']])) return false;
  editing = null;
  return true;
}

async function save(run) {
  const buttons = form.querySelectorAll('.bar button'), body = new FormData();
  body.set('data', JSON.stringify(saved()));
  for (const { file } of editing.documents) if (file) body.append('files', file);
  buttons.forEach(node => { node.disabled = true; });
  try {
    const { id } = await call('api/jobs', body);
    editing = null;
    host.select(id);
    if (run) await runNow(id).catch(error => notice(`Job saved. ${error.message}`));
    else notice('Job saved.');
    await refresh();
  } catch (error) { notice(error.message); }
  buttons.forEach(node => { node.disabled = false; });
}

function renderDocuments() {
  $('documents').replaceChildren(...editing.documents.map(file => el('li', {}, el('span', { textContent: file.name }), el('small', { textContent: size(file.size) }), button('Remove', () => { editing.documents = editing.documents.filter(other => other !== file); renderDocuments(); }, { className: 'link', ariaLabel: `Remove ${file.name}` }))));
}

function showSchedule() {
  const unit = fields.unit.value, dated = unit !== 'never', repeated = dated && unit !== 'once', only = { begin: dated, every: repeated, weekdays: unit === 'weeks', day: unit === 'months', until: repeated, hours: ['minutes', 'hours'].includes(unit) };
  form.querySelectorAll('[data-only]').forEach(node => { node.hidden = !only[node.dataset.only]; });
  $('every-unit').textContent = `Every How Many ${unit[0].toUpperCase()}${unit.slice(1)}${unit === 'minutes' ? ' (15 at Least)' : ''}`;
  clearTimeout(typing);
  typing = setTimeout(async () => {
    const request = ++previews, plan = schedule(), answer = await call('api/jobs/preview', plan).catch(error => ({ error: error.message }));
    if (request !== previews) return;
    $('dates').classList.toggle('danger', !!answer.error);
    $('dates').textContent = answer.error ? `Not ready: ${answer.error}` : `${answer.text}.${answer.dates.length ? ` Next runs: ${answer.dates.map(stamp => date(stamp, plan.time_zone)).join('; ')}.` : ''}`;
  }, 200);
}

function showAllowed() {
  const allow = ticked('allow'), interrupt = fields.busy.querySelector('[value="interrupt"]');
  interrupt.disabled = allow.includes('generation');  // the run would wait for its own generation
  if (interrupt.disabled && fields.busy.value === 'interrupt') fields.busy.value = 'idle';
  $('busy-info').textContent = STARTS[fields.busy.value];
  $('advice').hidden = !(allow.includes('web') && allow.includes('folders'));
}

form.onsubmit = event => { event.preventDefault(); save(false); };
form.oninput = event => { if (event.target.closest('#when')) showSchedule(); showAllowed(); };
fields.files.onchange = () => { editing.documents.push(...[...fields.files.files].map(file => ({ name: file.name, size: file.size, file }))); fields.files.value = ''; renderDocuments(); };
$('save-run').onclick = () => save(true);
$('cancel').onclick = () => attempt(async () => { if (await closeForm()) await refresh(); });
$('new-job').onclick = () => attempt(async () => { if (list && await closeForm()) newJob(); });
