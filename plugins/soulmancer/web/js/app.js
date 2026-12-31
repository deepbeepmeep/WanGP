// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Soulmancer page: the stage (one avatar, or a group of up to three), the conversation, the microphone and the cast editor.
import { AvatarPlayer, SpeechQueue, audioContext, setPlaybackPaused, softenPlayback } from './player.js';
import { changeStage } from './stage.js';
import { COLORS, Spectrum, voiceColors } from './spectrum.js';
import { Microphone } from './microphone.js';
import { LiveWords } from './live_words.js';
import { options, delivery, endpoints, micModes, thinkingDelays, bindOptions, saveOptions } from './options.js';
import { openMedia } from '../media_viewer.js';
import { activityBar, setActivity } from '../activity_bar.js';
import { mountConversation } from './conversation.js';

const params = new URLSearchParams(location.search);
const micModeOptions = Object.entries(micModes).map(([id, label]) => `<option value="${id}">${label}</option>`).join('');
function savedActivity() {
  try {
    const mode = localStorage.getItem('soulmancer.activity');
    if (['play', 'role', 'studio'].includes(mode)) {
      if (mode !== 'studio') localStorage.setItem('soulmancer.activity', 'studio');
      return 'studio';
    }
  } catch { /* browser storage disabled */ }
  return 'avatar';
}

function selectActivity(mode) {
  if (state.activity === mode) return;
  state.activity = mode;
  try { localStorage.setItem('soulmancer.activity', mode); } catch { /* use the session selection */ }
}

// Closing a tip remembers its exact wording, as in Showrunner. Starting a
// session only hides the current tips for the lifetime of this page.
const closedAdvice = new Set(), sessionAdvice = new Set();
try {
  const saved = JSON.parse(localStorage.getItem('soulmancer.advice'));
  if (Array.isArray(saved)) saved.forEach(text => closedAdvice.add(text));
} catch { /* browser storage disabled or invalid */ }

const state = {
  embedded: params.has('embedded'), config: null, avatars: [], voices: [], resolutions: [], kvCaches: [], memoryProfiles: [], weightsChoices: [], textEncoderChoices: [], upscalingChoices: [], upscalerChoices: [], memoryChoices: [], whileWorkingChoices: [], memory: { notes: [], deepy_shared: false }, maxGroup: 3, conversations: {}, groupConversations: [], status: { phase: 'idle', text: '' },
  session: null, transcript: [], streams: {}, speaking: null, audible: new Set(), revealing: new Map(), lineSeconds: {}, seenLines: new Set(), table: {}, tableSeen: null, lag: null, stats: '', deepy: { text: '', progress: null }, clips: [], menu: null,
  recording: null, editing: null, castDraft: null, pendingCastMode: null, startFraming: null, startAdvice: [], error: '', activity: savedActivity(),
};
const players = {};  // avatar id -> AvatarPlayer
let takes, takeDraft = {}, conversationPanel;
const performing = () => live() && state.session.performance;
const theater = () => live() && state.session.theater;
const audioOnly = () => live() && state.session.video === false;  // its characters are heard, each a ring of its voice's frequencies in the place of its picture
const directable = () => state.pendingRole == null && state.ready && ['playing','improvising','finished','waiting','queued'].includes(theater()?.phase);

async function startProduction(request) {
  audioContext();
  microphone.close();
  state.error = '';
  state.lag = inputClock = null;
  const resume = typeof request === 'string';
  const form = resume ? new FormData() : request;
  if (resume) form.set('conversation', request);
  applyState(await call('POST', resume ? 'api/studio/resume' : 'api/studio/free', form));
  render();
}

async function openPlay(templateId = '', blank = false) {
  const {openTheater} = await import('./theater.js');
  openTheater({state,call,esc,icon,toast,audioContext,templateId,blank,
    end:endSession, view:play => { selectActivity('studio'); viewConversation(play.id,play); },
    remove:async id => {
      const updated = await call('DELETE','api/conversations/'+encodeURIComponent(id));
      if (state.viewing?.id === id) state.viewing = null;
      applyState(updated);
      render();
    },
    start:async (body, resume = false) => {
      microphone.close();
      state.error = '';
      state.lag = inputClock = null;
      applyState(await call('POST',resume ? 'api/theater/resume' : 'api/theater/start',body));
      render();
    }});
}

const pauseSlot = () => live() ? '<span id="pause-slot">' + pauseButtonHtml() + '</span>' : '';

function directorHtml() {
  return `<div class="composer">
    <div class="play-roles" role="group" aria-label="Direct or speak as an actor">
      <button class="btn small" data-play-role="">Director</button>
      ${theater().cast.map(a=>`<button class="btn small" data-play-role="${esc(a.id)}" title="Speak as ${esc(a.name)}"><img alt="" src="${esc(a.portrait_url)}">${esc(a.name)}</button>`).join('')}
      <button class="btn small" id="play-continue" hidden>${icon('play')} Continue</button>
    </div>
    <div class="row"><button id="talk" class="talk grow">${icon('mic')}<span id="talk-text">Hold to Talk</span></button>${pauseSlot()}</div>
    <div class="row"><input id="text" class="input grow" maxlength="2000" autocomplete="off" value="${esc(state.playText)}">
      <button id="send" class="btn primary icon" aria-label="Send">${icon('send')}</button></div>
    <div class="studio-inputs">
      <button class="btn small" id="new-take">Say Exactly</button>
      <button class="btn small" id="studio-script">Script</button>
      <button class="btn small" id="studio-audio">Lip Sync</button>
    </div>
    <label class="studio-auto"><input type="checkbox" id="studio-auto">Let Deepy continue automatically</label>
    <ol id="director-queue" aria-label="Queued until Resume" hidden></ol>
    <div class="hint" id="director-note"></div></div>`;
}

function refreshDirector() {
  const group = document.querySelector('.play-roles');
  if (!group || !theater()) return;
  if (state.playRole == null && theater().cast.length) state.playRole = theater().free_stage ? theater().cast[0].id : '';
  const ready = directable(), role = state.playRole || '', busy = state.pendingRole ?? theater().processing;
  for (const button of group.querySelectorAll('[data-play-role]')) {
    button.setAttribute('aria-pressed',String(button.dataset.playRole === role));
    button.setAttribute('aria-busy',String(button.dataset.playRole === busy));
  }
  const paused = state.session.paused;
  const auto = document.getElementById('studio-auto');
  auto.checked = !!theater().auto_continue;
  auto.disabled = !state.ready || state.ending || ['analyzing','preparing','review'].includes(theater().phase);
  for (const button of document.querySelectorAll('.studio-inputs button')) button.disabled = !ready;
  const queue = document.getElementById('director-queue');
  const pending = theater().queued || [];
  queue.hidden = !pending.length;
  queue.innerHTML = pending.map(item => `<li><b>${esc(theater().cast.find(a => a.id === item.actor)?.name || 'Director')}</b> ${esc(item.text)}</li>`).join('');
  queue.scrollTop = queue.scrollHeight;
  group.querySelector('#play-continue').hidden = paused || !ready || !['waiting','finished'].includes(theater().phase);
  document.getElementById('talk').disabled = document.getElementById('send').disabled = !ready;
  document.getElementById('text').placeholder = role ? 'Your character’s line…' : 'Give a stage direction…';
  document.getElementById('director-note').textContent = busy != null ? (busy ? 'Processing your line…' : 'Processing your direction…') :
    !ready ? 'Preparing the next exchange…' : paused ? 'Send lines and directions in order. Press Resume to play them.' :
    role ? 'Your words will be spoken in the actor’s voice.' : 'Send to cut in. Pause first if you need time.';
}

async function directPlay(form, actor = state.playRole || '') {
  if (theater() && !directable()) throw Error('Wait for the stage to be ready.');
  const cursor = theater()?.queued?.length ? null : interruptPlayback();
  if (cursor) form.set('playback',JSON.stringify(cursor));
  form.set('actor',actor);
  form.set('conversation',viewedId());
  if (theater() && !state.session.paused && !form.has('started') && !form.get('edit')) form.set('started',String(beginInput()));
  state.pendingRole = actor;
  refreshDirector();
  try {
    await call('POST','api/theater/direct',form);
  } finally {
    state.pendingRole = null;
    refreshDirector();
  }
}

async function editPlayLine(id, edit) {
  const entry = state.transcript.find(e => e.id === id);
  const conversation = viewedId();
  if (!entry || !conversation || state.ending || (theater() && !directable())) return;
  if (theater()?.queued?.length) return toast('Resume the queued directions before editing the timeline.');
  if (theater() && edit === 'retake' && (entry.take || entry.recorded)) return openTake(entry);
  const resume = theater() && !state.session.paused && ['playing','improvising'].includes(theater().phase);
  if (resume) await togglePause();
  let sent = false;
  try {
    let form = new FormData();
    if (edit === 'delete') {
      if (!await window.wangpConfirm({title:'Delete this dialogue?', message:entry.name + ' · ' + entry.text,
        confirmText:'Delete', danger:true})) return;
    } else if (edit === 'rewind') {
      if (!await window.wangpConfirm({title:'Rewind to before this line?',
        message:'This removes the selected line and everything after it. The cast will wait for your direction.', confirmText:'Rewind', danger:true})) return;
    } else {
      const {editLine} = await import('./theater.js');
      const cast = theater()?.cast || Object.values(state.viewing?.play?.actors || {});
      form = await editLine(entry, esc, icon, edit === 'insert' ? cast : null, async file => {
        const data = new FormData();
        data.set('conversation', conversation);
        data.set('file', file);
        return (await call('POST', 'api/theater/transcribe', data)).text;
      });
      if (!form) return;
      if (edit === 'note' && form.has('redirect')) {
        if (!await window.wangpConfirm({title:'Replay from this direction?',
          message:'This replaces the direction and removes the rest of the production. The cast will perform a new continuation.',
          confirmText:'Replay from here', danger:true})) return;
        edit = 'redirect';
      }
    }
    if (conversation !== viewedId() || state.ending) return;
    form.set('edit',edit);
    form.set('target',id);
    if (edit === 'delete' || edit === 'note') {
      form.set('conversation', conversation);
      await call('POST','api/theater/direct',form);
      if (!live() && state.viewing?.id === conversation) await viewConversation(conversation, state.viewing.play);
      return;
    }
    await directPlay(form, form.get('actor') ?? entry.avatar ?? '');
    sent = true;
  } catch (error) { toast(error.message,'error'); }
  finally {
    if (!sent && resume && conversation === viewedId() && state.session?.paused) await togglePause();
  }
}
const playback = new SpeechQueue((id, avatar) => {
  players[avatar]?.forgetLine(id);
  if (theater()) syncStage();
  const timing = playback.lines.get(playback.first())?.timing;
  if (timing) answerTiming(timing);
  state.revealing.delete(id);
  refreshReplayButtons();
  refreshTranscript();
  refreshStatus();
  reportPlayback();
});
playback.onBuffer = refreshDeepy;
const discardedStreams = new Set();
const app = document.getElementById('app');
const ICONS = {
  chevron: '<path d="m6 9 6 6 6-6"/>',
  logo: '<path d="M12 3a6 6 0 0 1 6 6v1a6 6 0 0 1-12 0V9a6 6 0 0 1 6-6Z"/><path d="M4 21a8 8 0 0 1 16 0"/><path d="M9.5 10.5a3 3 0 0 0 5 0"/>',
  wave: '<path d="M3 10v4M7.5 6v12M12 3v18M16.5 7v10M21 10v4"/>',
  mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  send: '<path d="M4 12 20 4l-6 16-3-7-7-1Z"/>',
  clip: '<path d="m21 12-8.5 8.5a5 5 0 0 1-7-7L14 5a3.5 3.5 0 0 1 5 5l-8.5 8.5a2 2 0 0 1-3-3L15 8"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1Z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  eject: '<path d="M3 15 12 4l9 11H3Z"/><rect x="3" y="18" width="18" height="2" rx="1"/>',
  rewind: '<path d="M11 5 2 12l9 7zM22 5l-9 7 9 7z"/>',
  replay: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M10 9v6l5-3-5-3Z"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  play: '<path d="M7 4v16l13-8L7 4Z"/>',
  pause: '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>',
  keep: '<path d="M12 4v11M7 10l5 5 5-5"/><path d="M5 20h14"/>',
  import: '<path d="M12 20V9M7 14l5-5 5 5"/><path d="M5 4h14"/>',
  film: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 5v14M17 5v14M3 9.5h4M3 14.5h4M17 9.5h4M17 14.5h4"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.4a2.5 2.5 0 1 1 3.6 2.3c-.7.4-1.2.9-1.2 1.7v.4M12 16.8v.4"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5v.1"/>',
  book: '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v17H6.5A2.5 2.5 0 0 0 4 21.5z"/><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
  phone: '<rect x="7" y="2" width="10" height="20" rx="2"/><path d="M11 18h2"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  music: '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>',
  file: '<path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4"/>',
  copy: '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h1"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16v4Z"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  users: '<circle cx="9" cy="8" r="3.5"/><path d="M2 20a7 7 0 0 1 14 0"/><path d="M16 4.5a3.5 3.5 0 0 1 0 7M18 13.5a7 7 0 0 1 4 6.5"/>',
};
const icon = (name) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
const esc = (text) => String(text ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const avatarById = id => theater()?.cast?.find(a => a.id === id) || state.viewing?.play?.actors?.[id] || state.avatars.find(a => a.id === id);

async function call(method, path, body, signal) {
  const options = { method, headers: {}, signal };
  if (body instanceof FormData) options.body = body;
  else if (body !== undefined) { options.body = JSON.stringify(body); options.headers['Content-Type'] = 'application/json'; }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `${response.status} ${response.statusText}`);
  return data;
}

function toast(text, kind = '') {
  const element = document.createElement('div');
  element.className = `toast ${kind}`;
  element.textContent = text;
  document.getElementById('toasts').append(element);
  setTimeout(() => element.remove(), kind === 'error' ? 8000 : 4000);
}

// ------------------------------------------------------------------------------------------------------------------------------ theme

function applyTheme() {
  let theme = localStorage.getItem('soulmancer.theme');
  if (!theme && state.embedded) {
    try { theme = window.parent.document.body.classList.contains('dark') || window.parent.document.documentElement.classList.contains('dark') ? 'dark' : 'light'; } catch { theme = null; }
  }
  document.documentElement.dataset.theme = theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  conversationPanel?.theme();
  document.querySelectorAll('canvas.spectrum').forEach(canvas => canvas.spectrum?.draw());
}
applyTheme();
window.addEventListener('focus', applyTheme);

// ------------------------------------------------------------------------------------------------------------------------------ state

function applyState(data) {
  // A reused outline or saved draft can reach review before its start request
  // returns. Keep that newer review when an earlier snapshot arrives last.
  const active = theater();
  if (active?.phase === 'review' && data.session?.alive && data.session.conversation === state.session.conversation &&
      data.session.theater?.revision < active.revision) {
    data.session.theater = active;
    data.status = state.status;
  }
  // Preview a tab on the start screen. The server remembers the mode only
  // when a conversation actually starts, independently of Theater's cast.
  if (data.session?.alive && !data.session.theater) state.pendingCastMode = null;
  if (data.config) {
    if (state.pendingCastMode) data.config.mode = state.pendingCastMode;
    if (state.config && Object.keys(data.config).some(key=>key!=='show_deepy_tab' && JSON.stringify(state.config[key])!==JSON.stringify(data.config[key]))) {
      Object.values(players).forEach(player => player.resetPacing());
      state.lag = null;
      state.stats = '';
      inputClock = null;
    }
    state.config = data.config;
  }
  if (data.avatars) state.avatars = data.avatars;
  if ('distant_views' in data) state.distantViews = data.distant_views;
  if (data.voices) state.voices = data.voices;
  if (data.resolutions) state.resolutions = data.resolutions;
  if (data.kv_caches) state.kvCaches = data.kv_caches;
  if (data.deepy_engine_choices) state.deepyEngineChoices = data.deepy_engine_choices;
  if (data.bonsai_ram_choices) state.bonsaiRamChoices = data.bonsai_ram_choices;
  if (data.deepy_ram_advice !== undefined) state.deepyRamAdvice = data.deepy_ram_advice;
  if (data.voice_choices) state.voiceChoices = data.voice_choices;
  if (data.idle_auto) state.idleAuto = data.idle_auto;
  if (data.memory_profiles) state.memoryProfiles = data.memory_profiles;
  if (data.memory_choices) state.memoryChoices = data.memory_choices;
  if (data.while_working_choices) state.whileWorkingChoices = data.while_working_choices;
  if (data.weights_choices) state.weightsChoices = data.weights_choices;
  if (data.upscaler_choices) state.upscalerChoices = data.upscaler_choices;
  if (data.upscaling_choices) state.upscalingChoices = data.upscaling_choices;
  if (data.text_encoder_choices) state.textEncoderChoices = data.text_encoder_choices;
  if (data.start_advice) state.startAdvice = data.start_advice;
  if (data.session?.alive) state.startAdvice.forEach(text => sessionAdvice.add(text));
  if (data.max_group) state.maxGroup = data.max_group;
  if (data.personality_chars) state.personalityChars = data.personality_chars;
  if (data.you) state.you = data.you;
  if (data.user_voices) state.userVoices = data.user_voices;
  if ('export' in data) state.export = data.export;
  if ('transformer_loaded' in data) state.transformerLoaded = data.transformer_loaded;
  if (data.conversations) state.conversations = data.conversations;
  // A link from History previews a cast in this page without changing saved settings.
  if (!data.session?.alive && state.viewing?.selection) {
    Object.assign(state.config, state.viewing.selection);
    state.conversations[state.config.mode] = state.viewing.conversations;
  }
  if (data.group_conversations) state.groupConversations = data.group_conversations;
  if (data.status) state.status = data.status;
  if ('session' in data) state.ready = Boolean(data.session?.alive && data.session.ready);  // (each session's own: a new one loads again)
  if ('session' in data) {
    if (state.session && (!data.session?.alive || data.session.conversation !== state.session.conversation)) {
      if (document.getElementById('live-picker')) closeEditor();
      if (state.session.performance || state.session.theater) {
        takeDraft = {};
        if (document.getElementById('take-title')) closeEditor();
      }
      if (state.session.theater) {
        state.playText = ''; state.playRole = null;
        document.getElementById('play-dialog')?.close();
      }
      microphone.close();
      tableLaunch++;
      window.WanGPAppPlayer?.close();
      playback.lines.clear();
      state.revealing.clear();
      discardedStreams.clear();
      for (const player of Object.values(players)) player.discard();
    }
    if (state.session?.conversation !== data.session?.conversation) {
      state.stats = data.session?.stats || '';
      state.playRole = data.session?.theater?.free_stage ? null : '';
    }
    state.deepy = data.session?.alive ? data.session.activity || {} : {};
    // An earlier GET may finish after the Pause or Resume acknowledgement.
    if (data.session?.alive && data.session.conversation === state.session?.conversation &&
        data.session.pause_revision < state.session.pause_revision) {
      data.session.paused = state.session.paused;
      data.session.pause_revision = state.session.pause_revision;
    }
    if (data.session?.alive && data.session.paused && !state.session?.paused && !data.session.theater) microphone.pause();
    state.session = data.session;
    if (data.session?.alive) state.startFraming = null;
    setPlaybackPaused(Boolean(data.session?.alive && (data.session.paused || microphone.turn?.playback)));
    if (!data.session?.alive) {
      // When End Session disappears the live timing popup would land under the pointer, over the picker.
      state.lag = null;
      state.revealing.clear();
      playback.lines.clear();
      discardedStreams.clear();
      state.ending = false;
      if (state.nextActivity) {
        const mode = state.nextActivity;
        state.nextActivity = null;
        queueMicrotask(()=>chooseActivity(mode));
      }
      for (const [id, player] of Object.entries(players)) {
        player.silence();
        player.close();
        player.dropSpare();
        delete players[id];
      }
    }
    if (data.session) {
      state.transcript = data.session.transcript || [];
      state.streams = { ...data.session.streams };
      state.presentFrom = { ...data.session.present_from };
      state.speaking = data.session.speaking;
      state.clips = data.session.clips || [];
      state.table = data.session.table || {};
      // the speech lengths of the lines said: a page that reconnected lost their events (its texts stopped short, its fallback never came)
      Object.entries(data.session.line_seconds || {}).forEach(([line, seconds]) => { if (!(line in state.lineSeconds)) lineAudio(line, seconds); });
      state.tableSeen ??= new Set(Object.values(state.table).flat().map(item => item.key));  // (what a page finds on opening is not put down again)
    }
  }
  if (!live() && state.viewing?.loaded) { state.transcript = state.viewing.transcript; state.clips = state.viewing.clips; }
}

// Without a running session the page shows a conversation of the cast (its latest, or one chosen under Conversations): its messages, the
// replays of its lines and its export; Resume continues it
const viewedId = () => live() ? state.session.conversation : state.viewing?.id || null;
const latestForMode = () => state.conversations[state.config.mode]?.find(item => !item.performance);
const conversationItems = () => state.config.mode === 'group'
  ? [...new Map([...state.groupConversations, ...(state.conversations.group || [])].map(item => [item.id, item])).values()].sort((a, b) => b.updated - a.updated)
  : state.conversations.solo || [];

function syncViewing() {
  if (live()) {
    selectActivity(theater() ? 'studio' : 'avatar');
    state.viewing = null;
    return;
  }
  if (state.activity === 'studio') {
    if (!state.viewing) { state.transcript = []; state.clips = []; }
    return;
  }
  const key = castIds().join();
  if (state.viewing && state.viewing.key === key) return;
  const ended = state.session && !state.session.theater && !state.session.performance && (state.session.cast || []).join() === key ? state.session.conversation : null;
  const id = ended || latestForMode()?.id;
  if (id) viewConversation(id);
  else { state.viewing = { id: null, key, loaded: true, transcript: [], clips: [] }; state.transcript = []; state.clips = []; }
}

async function viewConversation(id, play = null, opening = false) {
  const viewing = state.viewing = { id, key: castIds().join(), loaded: false };
  state.transcript = [];
  state.clips = [];
  try {
    const data = await call('GET', `api/conversations/${encodeURIComponent(id)}` + (opening ? '?opening=true' : ''));
    if (state.viewing !== viewing || live()) return;
    if (opening) {
      play = data.production;
      state.activity = play ? 'studio' : 'avatar';
      if (data.selection) {
        Object.assign(state.config, data.selection);
        state.conversations[data.selection.mode] = data.conversations;
        Object.assign(viewing, {key: castIds().join(), selection:data.selection, conversations:data.conversations});
      }
    }
    data.transcript.forEach(entry => state.seenLines.add(entry.id));  // (shown at once, without rising in)
    state.viewing = { ...viewing, play: play && {...play, actors:data.actors, draft_video:data.draft_video}, loaded: true, transcript: data.transcript, clips: data.clips };
    state.transcript = data.transcript;
    state.clips = data.clips;
    render();
  } catch (error) { toast(error.message, 'error'); }
}

const live = () => Boolean(state.session && state.session.alive);
// the start card stays while a session launches (the voice, Deepy and the avatar loading, the greeting prepared): nothing can be done yet
const READY_PHASES = ['speaking', 'listening', 'hearing', 'paused'];
// The generated cast may be ahead of the speaker on the audio clock.
const stageIds = () => playback.lines.get(playback.first())?.stage || theater().visible;
const selectedCast = selection => selection.mode === 'group' ? selection.group : [selection.solo];
const castIds = () => live() ? (theater() ? stageIds() : state.session.cast) : selectedCast(state.config);
// Both session overrides start from the close portrait, even for an avatar saved as Full Body.
const sessionPortrait = avatar => ((live() ? state.session.framing : state.startFraming) && avatar.close_url) || avatar.portrait_url;

// ------------------------------------------------------------------------------------------------------------------------------ render

let startStill = false;  // the start card drawn again (a choice on it): its entrance does not play again

const atBottom = panel => panel.scrollHeight - panel.clientHeight - panel.scrollTop <= 2;

function render() {
  syncViewing();
  const pickerTop = app.querySelector('#start-choices .picker')?.scrollTop;
  const previous = document.getElementById('transcript');
  const sameChat = previous && previous.dataset.chat === (viewedId() || '');
  if (!sameChat || !live() || theater()) state.unsentWords = '';
  const draft = sameChat && live() && !theater() ? app.querySelector('.composer #text')?.value : '';
  const top = sameChat && !atBottom(previous) ? previous.scrollTop : null;
  startStill = Boolean(app.querySelector('.start-inner'));
  const play = theater() || state.viewing?.play;
  const mode = state.activity;
  const inspect = state.config.show_deepy_tab;
  if (!inspect) state.chatOpen = false;
  const cast = castIds().map(avatarById).filter(Boolean);
  const group = cast.length > 1;
  app.innerHTML = `
    <header class="topbar">
      <div class="brand"><div class="brand-mark">${icon('logo')}</div><span>Soulmancer</span></div>
      <div class="seg" id="activity" role="group" aria-label="Session type">
        ${[['avatar','Avatar'],['studio','Studio']].map(([key,title])=>
          `<button data-activity="${key}" ${key==='studio' ? 'id="studio-start"' : key==='avatar' ? 'aria-haspopup="dialog" title="Choose an avatar or group"' : ''} class="${key===mode ? 'on' : ''}" aria-pressed="${key===mode}">${title}${key==='avatar' ? icon('chevron') : ''}</button>`).join('')}
      </div>
      ${statusBarHtml(cast)}

      ${live() ? `<button class="btn small danger" id="end" title="Return to the cast and keep the models loaded" ${state.ending ? 'disabled' : ''}>${icon('stop')}<span class="btn-text">${state.ending ? 'Ending…' : 'End Session'}</span></button>` : ''}
      ${(live() && state.session.video) || (state.status.phase === 'idle' && state.transformerLoaded) ? `<button class="btn small" id="unload-transformer" aria-label="Unload" title="${live() ? 'End the session and unload' : 'Unload'} the Vidu transformer, refiner and text encoder. Clear cached Deepy checkpoints for all apps and chat." ${state.ending ? 'disabled' : ''}>${icon('eject')}<span class="btn-text">Unload</span></button>` : ''}
      <button class="btn ghost" id="guide" title="How Soulmancer works">${icon('help')}<span class="btn-text">Guide</span></button>
      <button class="btn ghost icon" id="you" title="About You">${icon('user')}</button>
      <button class="btn ghost icon" id="cast" title="Manage Avatars">${icon('users')}</button>
      <button class="btn ghost icon" id="settings" title="Settings">${icon('gear')}</button>
      <button class="btn ghost icon" id="theme" title="Light or dark">${icon('sun')}</button>
    </header>
    ${!live() && !['loading','ending'].includes(state.status.phase) ? startAdviceHtml() : ''}
    <div class="workspace">
      <div class="stage-wrap">

        <div class="stage ${live() && group ? 'group' : ''}" id="stage" ${theater() ? `data-play="${esc(theater().phase)}"` : ''}>${live() ? cast.map(seatHtml).join('') : ''}</div>
        ${live() && state.ready ? theater() || performing() ? '' : audioSwitchHtml(audioOnly()) : startCardHtml(cast)}
      </div>
      <aside class="side">
        <div class="side-head">${inspect ? `<div class="pane-tabs" role="tablist" aria-label="Conversation view">
          <button role="tab" id="dialogue-tab" aria-controls="transcript">${mode === 'studio' ? 'Timeline' : 'Conversation'}</button>
          <button role="tab" id="deepy-tab" aria-controls="deepy-pane">Deepy</button></div>` : mode === 'studio' ? 'Timeline' : 'Conversation'}
          <div class="grow"></div>${inspect || mode === 'studio' && !play ? '' : `<span class="lag">${cast.map(a => esc(a.name)).join(' · ')}</span>`}
          <button class="btn small ghost icon" id="export" ${mode === 'studio' && !play ? 'hidden' : ''} title="${mode === 'studio' ? 'Export production' : 'Export conversation'}" aria-haspopup="dialog">${icon('film')}</button>
          <button class="btn small ghost" id="conversations" ${mode === 'studio' ? 'hidden' : ''} title="${group ? 'Your group conversations' : `Your conversations with ${esc(cast.map(a => a.name).join(' & '))}`}">${icon('list')} Conversations</button>
          <div id="export-slot">${exportHtml()}</div></div>
        ${state.menu === 'conversations' ? conversationsMenuHtml() : ''}
        ${inspect ? `<section id="deepy-pane" role="tabpanel" aria-labelledby="deepy-tab" hidden>
          <select class="select" aria-label="Writing step" hidden></select><small class="muted">No messages in this session yet.</small></section>` : ''}
        <div class="transcript" id="transcript" ${inspect ? 'role="tabpanel" aria-labelledby="dialogue-tab"' : ''}>${transcriptHtml()}</div>
        ${theater() ? directorHtml() : mode === 'studio' ? '' : `<div class="composer">
          <div class="row">
            <button class="talk grow" id="talk" ${live() ? '' : 'disabled'}>${icon('mic')}<span id="talk-text">Hold to Talk</span></button>${pauseSlot()}
            <select class="select" id="mic-mode" aria-label="Microphone mode" title="Automatic modes keep the microphone open on this page. Use headphones for interruptions." ${live() ? '' : 'disabled'}>
              ${micModeOptions}
              <option value="settings">Mic settings…</option>
            </select>
          </div>
          <div class="row">
            <button class="btn icon" id="upload" title="Share media, text, PDF or Office documents" ${live() ? '' : 'disabled'}>${icon('clip')}</button>
            <input class="input grow" id="text" value="${esc(draft)}" placeholder="${live() ? 'Type a message…' : 'Start a session to talk'}" ${live() ? '' : 'disabled'} autocomplete="off">
            <button class="btn primary icon" id="send" aria-label="Send" title="Send typed text or finish the live voice message" ${live() ? '' : 'disabled'}>${icon('send')}</button>
          </div>
          <div id="unsent-voice" hidden><button id="insert-voice"></button><button id="discard-voice" aria-label="Discard unsent words">×</button></div>
          <div class="hint">Hold <span class="kbd">Space</span> to speak · <span class="kbd">Enter</span> sends text or live words</div>
          <input type="file" id="file" class="hidden" accept="image/*,video/*,audio/*,${window.deepyDocumentTypes.join(',')}">
        </div>`}
      </aside>
    </div>`;
  bind();
  if (pickerTop) app.querySelector('#start-choices .picker')?.scrollTo(0, pickerTop);
  bindTables(document.getElementById('stage'));
  bindTables(document.getElementById('transcript'));
  if (theater()?.phase === 'review') openPlay();
  if (live()) attachPlayers(cast);
  showCutaway();
  cast.forEach(avatar => tableItems(avatar.id).forEach(item => state.tableSeen?.add(item.key)));
  const transcript = document.getElementById('transcript');
  transcript.dataset.chat = viewedId() || '';
  transcript.scrollTop = top ?? transcript.scrollHeight;
  try { window.parent.WanGPAddonNavigation?.headerButton(window.frameElement, app.querySelector('.topbar'), 'btn ghost icon'); } catch { /* opened on its own */ }
}

// ------------------------------------------------------------------------------------------------------------------------------ tables

// A character's seat: its card, and below it the virtual table where it puts what it made for the user (soulmancer_table): opened in WanGP's
// media viewer, kept in the user's WanGP gallery with the button shown on hover.
// a card's shape (width / height): its character's video, or in a group the size the characters share (the narrowest portrait's); a voice's ring is round
const cardAspect = (avatar) => {
  const cast = castIds().map(avatarById).filter(Boolean);
  if (audioOnly()) return cast.length > 1 ? 1 : 1.35;
  if (cast.length === 1 && avatar.solo_aspect && (avatar.framing !== 'body' || state.session?.framing)) return avatar.solo_aspect;
  const aspect = a => (state.session?.framing && a.close_aspect) || a.aspect || 0.5625;
  return cast.length > 1 ? Math.min(...cast.map(aspect)) : aspect(avatar);
};

function seatHtml(avatar) {
  const items = tableItems(avatar.id);
  return `<div class="seat ${items.length ? 'tabled' : ''}" data-seat="${esc(avatar.id)}" style="--ar: ${cardAspect(avatar)}">${tileHtml(avatar)}<div class="table" data-table="${esc(avatar.id)}">${tableHtml(items)}</div></div>`;
}

let tableLaunch = 0;
const tableItems = id => live() && !theater() ? state.table[id] || [] : [];
const tableUrl = item => `api/table/${encodeURIComponent(viewedId())}/${encodeURIComponent(item.key)}`;

function updateCastLabel(cast) {
  const names = document.querySelector('.side-head > .lag');
  if (names) names.textContent = cast.map(a => a.name).join(' · ');
}

// Prepare new canvases offstage. Keep the old composition until the first staged
// pictures arrive, without remounting the chat, microphone or director's text input.
function changeCast() {
  const stage = document.getElementById('stage');
  const cast = castIds().map(avatarById).filter(Boolean);
  const old = new Map([...stage.querySelectorAll('[data-seat]')].map(el => [el.dataset.seat, el]));
  const seats = cast.map(avatar => {
    if (old.has(avatar.id)) return old.get(avatar.id);
    const template = document.createElement('template');
    template.innerHTML = seatHtml(avatar);
    const seat = template.content.firstElementChild;
    bindReplay(seat);
    return seat;
  });
  const reveal = () => {
    if (!stage.isConnected || stage.reveal !== reveal) return;
    // A retake renders only the selected actor. Its silent partners may have no live stream.
    const {phase, processing} = theater();
    if (seats.some(seat => (phase === 'playing' || phase === 'directing' && seat.dataset.seat === processing)
        && !seat.querySelector('.tile.live'))) return;
    stage.reveal = null;
    changeStage(stage, theater().card_motion, () => {
      for (const seat of old.values()) if (!seats.includes(seat)) seat.remove();
      stage.classList.toggle('group', cast.length > 1);
      seats.forEach(seat => stage.append(seat));
    });
    updateCastLabel(cast);
    refreshReplayButtons();
    showCutaway();
  };
  stage.reveal = reveal;
  attachPlayers(cast, seats, reveal);
  reveal();
}

// Media borrows the third position until the original timed cutaway ends.
function showCutaway() {
  const stage = document.getElementById('stage');
  const shot = theater()?.cutaway, motion = theater()?.card_motion;
  let overlay = document.getElementById('play-cutaway');
  if (overlay && overlay.dataset.key !== shot?.key) {
    overlay.querySelector('video,audio')?.pause();
    changeStage(stage, motion, () => {
      overlay.remove();
      stage.classList.remove('show-media');
    });
    overlay = null;
  }
  if (!shot) return;
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'play-cutaway';
    const card = shot.kind !== 'audio' && motion !== 'off';
    overlay.className = 'play-media ' + (card ? 'media-card' : 'media-full');
    overlay.dataset.key = shot.key;
    const media = document.createElement(shot.kind === 'image' ? 'img' : shot.kind);
    media.src = tableUrl(shot);
    media.playsInline = true;
    media.alt = shot.name;
    overlay.append(media);
    if (shot.kind === 'audio') {
      const title = document.createElement('strong');
      title.textContent = shot.name;
      overlay.prepend(title);
      media.controls = true;
    }
    changeStage(stage, motion, () => {
      stage.classList.toggle('show-media', card);
      stage.append(overlay);
    });
  }
  const player = overlay.querySelector('video,audio');
  if (player && state.session.paused) player.pause();
  else if (player?.paused) player.play().catch(() => { player.controls = true; });
}

function tableHtml(items, chat = false) {
  return items.map(item => {
    const url = tableUrl(item), arriving = !chat && state.tableSeen && !state.tableSeen.has(item.key);
    const thumb = item.kind === 'app' ? `<img src="${url}/preview" alt="" draggable="false"><span class="table-app-name">${esc(item.name)}</span><span class="table-app-play">${icon('play')} Play</span>`
      : chat && ['video', 'image'].includes(item.kind) ? `<img src="${url}/thumbnail" loading="lazy" decoding="async" alt="" draggable="false"><span class="table-app-name">${esc(item.name)}</span>${item.kind === 'video' ? `<span class="table-play">${icon('play')}</span>` : ''}`
      : item.kind === 'image' ? `<img src="${url}" alt="" draggable="false">`
      : item.kind === 'video' ? `<video src="${url}#t=0.1" muted playsinline preload="metadata"></video><span class="table-play">${icon('play')}</span>`
      : `<div class="table-file">${icon(item.kind === 'audio' ? 'music' : 'file')}<span>${esc(item.name)}</span></div>`;
    return `<div class="table-item ${arriving ? 'arriving' : ''}" data-item="${esc(item.key)}" title="${item.kind === 'app' ? 'Play ' : ''}${esc(item.name)}" aria-label="${item.kind === 'app' ? 'Play ' : ''}${esc(item.name)}" role="button" tabindex="0">${thumb}
      <button class="keep" data-keep="${esc(item.key)}" title="Copy to my WanGP gallery" aria-label="Copy to my WanGP gallery">${icon('keep')}</button></div>`;
  }).join('');
}

function refreshTable(id) {
  const seat = document.querySelector(`.seat[data-seat="${CSS.escape(id)}"]`);
  if (!seat) return;
  const items = tableItems(id);
  seat.classList.toggle('tabled', items.length > 0);
  seat.querySelector('.table').innerHTML = tableHtml(items);
  items.forEach(item => state.tableSeen?.add(item.key));
}

async function keepMedia(item, button) {
  if (button) button.disabled = true;
  try {
    await call('POST', `${tableUrl(item)}/keep`);
    toast(`${item.name} is in your WanGP gallery.`);
  } catch (error) { toast(`Not copied: ${error.message}`, 'error'); }
  finally { if (button) button.disabled = false; }
}

function appReport(text) {
  const input = document.getElementById('text');
  if (!input) return;
  input.value = text + input.value;
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

async function playTableApp(item, card) {
  if (card.hasAttribute('aria-busy')) return;
  if (!window.WanGPAppPlayer?.openApp) return toast('Restart WanGP and refresh Soulmancer to play apps here.', 'error');
  const launch = ++tableLaunch, url = tableUrl(item);
  card.setAttribute('aria-busy', 'true');
  try {
    const app = await call('POST', `${url}/app`);
    if (launch !== tableLaunch || !card.isConnected) return;
    if (!window.WanGPAppPlayer.openApp({ ...app, downloadUrl: url, onReport: appReport })) {
      toast('The app player is unavailable. Refresh the Soulmancer page.', 'error');
    }
  } catch (error) {
    if (launch === tableLaunch) toast(error.message, 'error');
  } finally { card.removeAttribute('aria-busy'); }
}

function bindTables(stage) {
  if (!stage) return;
  stage.addEventListener('error', event => {
    if (event.target.matches?.('.table-item img') && event.target.parentElement.querySelector('.table-app-name')) event.target.hidden = true;
  }, true);
  const find = element => {
    const seat = element.closest('.seat'), key = element.closest('[data-item]')?.dataset.item;
    const id = element.closest('.msg')?.dataset.id;
    const items = seat ? tableItems(seat.dataset.seat) : state.transcript.find(entry => entry.id === id)?.items || [];
    return { items, item: items.find(item => item.key === key) };
  };
  const open = element => {
    const { items, item } = find(element);
    if (!item) return;
    if (item.kind === 'app') return playTableApp(item, element.closest('[data-item]'));
    tableLaunch++;
    // The viewer locates the selection by object identity in the navigable list.
    const media = items.filter(entry => entry.kind !== 'app').map(entry => ({ ...entry, url: tableUrl(entry) }));
    openMedia(media.find(entry => entry.key === item.key), { items: media, root: document.getElementById('overlay-root'),
      actions: [{ label: 'Keep', title: 'Copy to my WanGP gallery', icon: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS.keep}</svg>`, run: (shown, button) => keepMedia(shown, button) }] });
  };
  stage.addEventListener('click', event => {
    const keep = event.target.closest('[data-keep]');
    if (keep) { event.stopPropagation(); const { item } = find(keep); if (item) keepMedia(item, keep); return; }
    if (event.target.closest('[data-item]')) open(event.target);
  });
  stage.addEventListener('keydown', event => {
    if ((event.key === 'Enter' || event.key === ' ') && event.target.matches('[data-item]')) {
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) open(event.target);
    }
  });
}

function tileHtml(avatar) {
  const clips = state.clips.filter(clip => clip.avatar === avatar.id && !playback.lines.has(clip.id));
  const picture = audioOnly() ? `<canvas class="spectrum" role="img" aria-label="The voice of ${esc(avatar.name)}"></canvas>` : `<img src="${esc(sessionPortrait(avatar))}" alt=""><canvas width="0"></canvas>`;
  return `<div class="tile ${audioOnly() ? 'voice' : ''} ${state.audible.has(avatar.id) ? 'speaking' : ''}" data-avatar="${esc(avatar.id)}" style="--ar: ${cardAspect(avatar)}">
      ${picture}
      <div class="name"><span class="live-dot"></span>${esc(avatar.name)}</div>
      ${clips.length ? `<button class="replay-btn" data-replay="${esc(avatar.id)}" title="Replay what ${esc(avatar.name)} said">${icon('replay')}</button>` : ''}
      ${state.menu === `replay:${avatar.id}` ? `<div class="replay-menu">${clips.slice().reverse().map(clip => `<button data-clip="${esc(clip.id)}"><span class="when">${clockText(clip.time)}</span><span class="what">${esc(clip.text)}</span></button>`).join('')}</div>` : ''}</div>`;
}

const clockText = (seconds) => new Date(seconds * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const dayText = (seconds) => new Date(seconds * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });

function stageStatus(cast) {
  const phase = state.status.phase;
  if (!live() && state.activity === 'studio') return { text: state.viewing?.play?.title || 'Studio', detail: '', busy: false, progress: null };
  const show = !state.session?.paused && phase !== 'ending';
  const speaking = show && playback.lines.has(playback.first());
  const task = show && state.deepy.text ? state.deepy.text + '…' : '';
  const play = theater() || state.viewing?.play;
  const chapter = playback.lines.get(playback.first())?.chapter || play?.scene;
  const context = play ? [play.title, !play.free_stage && chapter && `Chapter ${chapter} / ${play.scenes}`, play.draft_video && 'Preview quality'].filter(Boolean).join(' · ') : '';
  const reviewing = play?.phase === 'review';
  const fallback = state.session?.paused ? 'Paused' : reviewing ? 'Ready for review'
    : play && phase === 'loading' && state.status.text ? state.status.text : phaseText(cast);
  const buffering = speaking && playback.lines.get(playback.first())?.buffering;
  const primary = buffering ? 'Buffering dialogue' : task && !speaking ? task : fallback;
  const progress = task && state.deepy.progress != null ? Math.min(100, Math.max(0, state.deepy.progress)) : null;
  const queued = play && speaking && playback.lines.size > 1 ? `${playback.lines.size - 1} queued` : '';
  const detail = [speaking && task, task && state.deepy.detail, queued, context].filter(Boolean).join(' · ');
  const clean = text => text.replace(/\bDeepy\b/gi, '').replace(/\s+/g,' ').trim();
  return { text: clean(primary), detail: clean(detail), progress, busy: buffering || !!task || show && !reviewing && ['thinking','loading','waking','hearing'].includes(phase) };
}

function liveStats() {
  const rendering = theater() && !state.deepy.text && state.renderStats;
  return rendering && playback.lines.has(rendering.line) ? rendering.text : state.stats;
}

function statusBarHtml(cast) {
  const stats = liveStats(), bar = activityBar(stageStatus(cast));
  bar.id = 'stage-activity';
  bar.dataset.phase = state.status.phase;
  return `<div class="statusbar">
    ${bar.outerHTML}
    <div class="status-stats">
      <span class="lag" id="lag">${lagText()}</span>
      <span id="live-stats" title="${esc(state.stats)}" ${stats ? '' : 'hidden'}>${esc(stats)}</span>
    </div>
  </div>`;
}

function conversationsMenuHtml() {
  // solo: the character's conversations; group: those of every group (its characters' faces), resuming one brings its group back
  const group = state.config.mode === 'group';
  const items = conversationItems().filter(item => !item.performance);  // (a group of one character keeps its conversations as that character's)
  const current = viewedId();
  const faces = (item) => (item.cast || []).map(avatarById).filter(Boolean).map(a => `<img src="${esc(a.portrait_url)}" alt="" title="${esc(a.name)}">`).join('');
  return `<div class="conversations-menu">
      <button class="new" data-conversation="new">${icon('plus')} New Conversation</button>
      ${items.map(item => `<div class="conversation ${item.id === current ? 'on' : ''}"><button data-conversation="${esc(item.id)}" ${group ? `data-cast="${esc(item.cast.join(','))}"` : ''}>
          <span class="title-line">${group ? `<span class="faces">${faces(item)}</span>` : ''}<span class="what">${esc(item.title || 'Conversation')}</span></span>
          <span class="when">${group ? `${esc(item.cast.map(id => avatarById(id)?.name || id).join(', '))} · ` : ''}${dayText(item.updated)} · ${item.lines} lines</span></button>
        ${item.id === current && live() ? '' : `<button class="btn small ghost icon" data-delete-conversation="${esc(item.id)}" title="Delete this conversation">${icon('trash')}</button>`}</div>`).join('')}
      ${items.length ? '' : '<div class="empty-note">No conversation yet.</div>'}</div>`;
}

function castTabsHtml(mode, area) {
  const main = area === 'start';
  return `<div class="cast-tabs" id="${main ? 'start-mode' : 'draft-mode'}" role="tablist" aria-label="${main ? 'Session cast' : 'Cast size'}">
    ${[['solo','Solo','user'],['group','Group','users']].map(([key,label,symbol]) =>
      `<button role="tab" data-mode="${key}" id="${area}-${key}" aria-controls="${area}-choices" aria-selected="${mode === key}" tabindex="${mode === key ? 0 : -1}">${icon(symbol)} ${label}</button>`).join('')}
  </div>`;
}

function bindCastTabs(list, select) {
  if (!list) return;
  const tabs = list.querySelectorAll('button');
  tabs.forEach((button, i) => {
    button.onclick = () => {
      if (button.getAttribute('aria-selected') !== 'true') select(button.dataset.mode);
    };
    button.onkeydown = event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      tabs[event.key === 'Home' ? 0 : event.key === 'End' ? 1 : 1-i].click();
    };
  });
}

function startAdviceHtml() {
  const tips = state.startAdvice.map((text, i) => closedAdvice.has(text) || sessionAdvice.has(text) ? '' :
    `<div class="start-advice" role="note">${icon('info')}<span id="tip-${i}">${esc(text)}</span>
      <button class="btn small ghost icon" data-dismiss-advice="${i}" aria-label="Dismiss tip" aria-describedby="tip-${i}" title="Dismiss tip">${icon('x')}</button>
    </div>`).join('');
  return tips ? `<div class="setup-notices">${tips}</div>` : '';
}

// On the start card it is the next conversation's choice, on the stage the running one changes at once (toggleAudioOnly).
function audioSwitchHtml(on) {
  return `<button class="audio-switch" id="audio-only" role="switch" aria-checked="${on}" ${state.ending ? 'disabled' : ''}
    title="${on ? 'Turn off to see the avatars, animated live' : 'Talk by voice alone: the avatars become a ring that moves with their voice, and the video model is not loaded'}">${icon('wave')}<span>Audio Only</span><i></i></button>`;
}

function framingSwitchHtml(cast) {
  if (!state.distantViews || !state.config.video) return '';
  const paired = cast.filter(a => a.close_url && a.body_url);
  const saved = new Set(paired.map(a => a.framing));
  const choices = [
    ['close', 'Close-Up', 'Keep everyone in close-up for this session, including during actions.'],
    ['auto', 'Auto', paired.length ? 'Use full body for actions and return to close-up for conversation. Only avatars with both images can switch.'
      : 'Add a full-body image in Manage Avatars to enable Auto.'],
  ];
  // A fixed wide shot or different choices in a group cannot be represented by either override.
  const separateDefault = saved.size > 1 || saved.has('body');
  if (separateDefault) {
    choices.unshift(['', saved.size === 1 && paired.length === cast.length ? 'Full Body' : 'Saved', 'Use each avatar’s saved framing.']);
  }
  const current = !paired.length ? 'close' : state.startFraming ?? (separateDefault ? '' : paired[0].framing);
  return `<div class="seg" id="session-framing" role="group" aria-label="Session framing">
    ${choices.map(([value, name, hint]) => `<button type="button" data-framing="${value}" class="${current === value ? 'on' : ''}"
      aria-pressed="${current === value}" title="${esc(hint)}" ${value === 'auto' && !paired.length ? 'disabled' : ''}>${name}</button>`).join('')}
  </div>`;
}

function startCardHtml(cast, draft = null) {
  if (state.viewing?.play && !live()) return `<div class="start-card"><div class="start-inner"><h1>${esc(state.viewing.play.title || 'Studio')}</h1>
    <p>Replay or edit lines in the timeline, resume on stage or export the production.</p>
    <div class="start-actions"><button class="btn" id="play-back">Back</button><button class="btn primary" id="studio-resume">Resume</button>
      <button class="btn" id="play-export">Export</button>
      <button class="btn ghost icon" aria-label="Delete production" data-delete-conversation="${esc(state.viewing.id)}">${icon('trash')}</button></div></div></div>`;
  if (!live() && state.activity === 'studio') return `<div class="start-card"><div class="start-inner still studio-home">
    <h1>Studio</h1>
    <div class="studio-paths">
      <button id="free-stage">${icon('mic')}<b>Free Stage</b><span>Type a script, record a line or lip-sync audio.</span></button>
      <button id="play-setup">${icon('book')}<b>Create a Production</b><span>Plan a story, review the cast and direct the performance.</span></button>
    </div>
    <div id="studio-library"><div class="label">Saved productions</div></div>
  </div></div>`;
  const selection = draft || state.config;
  const switching = draft && castChanged(draft);
  const loading = !draft && (live() || ['loading', 'ending'].includes(state.status.phase));
  const latest = latestForMode();
  const viewed = conversationItems().find(item => item.id === state.viewing?.id);
  const names = cast.map(a => a.name);
  const title = theater() ? theater().title || 'Studio' : names.length > 1 ? `${names.slice(0, -1).join(', ')} & ${names.at(-1)}` : names[0] || 'Your avatar';
  const still = draft ? document.getElementById('live-picker') : startStill;
  return `<div class="${draft ? 'modal-back' : 'start-card'}"><div class="start-inner ${still ? 'still' : ''}"
      ${draft ? 'id="live-picker" role="dialog" aria-modal="true" aria-label="Choose an avatar or group"' : ''}>
      ${loading ? '' : castTabsHtml(selection.mode, 'start')}
      <div ${loading ? '' : `id="start-choices" role="tabpanel" aria-labelledby="start-${selection.mode}"`}>
      <div class="cast-faces">${cast.map(a => `<img src="${esc(sessionPortrait(a))}" alt="">`).join('')}</div>
      <h1 title="${esc(title)}">${esc(title)}</h1>

      <p>${theater() ? '' : loading ? 'Getting everything ready: the first start loads the models, later ones are quick.' :
        draft ? (selection.mode === 'group' ? `Pick up to ${state.maxGroup} avatars in seating order.` : 'Choose an avatar to talk to.') :
        viewed && viewed.id !== latest?.id ? `Your conversation of ${esc(dayText(viewed.updated))} is shown: resume it, or start a new one. Replay its lines or export it as a video meanwhile.` :
        latest ? `Your last conversation (${esc(dayText(latest.updated))}) is kept: carry on where you left off, or start a new one. Earlier ones are under Conversations.` : state.config.video ? 'Talk face to face: speak or type, and the answer comes aloud, animated live.' : 'Speak or type, and the answer comes aloud.'}</p>
      ${loading ? `<div class="loading-line">${theater()?.phase === 'review' ? '' : '<span class="spinner"></span>'}<span id="loading-text">${esc(state.status.text || 'Starting')}</span></div>
      ${theater()?.phase === 'review' ? '<button class="btn primary" id="play-review">Review story and cast</button>' : ''}
      ${live() ? `<div class="start-actions"><button class="btn lg ghost" id="cancel-start">${icon('x')} Cancel</button></div>` : ''}` : `
      ${pickerHtml(selection)}
      ${draft ? '' : `<div class="start-audio">${audioSwitchHtml(!state.config.video)}${framingSwitchHtml(cast)}</div>`}
      <div class="start-actions">
        ${draft ? `
          <button class="btn primary lg" id="start">${icon('play')} ${switching ? 'Switch Cast' : 'Back to Avatar'}</button>
          ${switching ? '<button class="btn lg" id="cancel">Cancel</button>' : ''}` : `
          <button class="btn primary lg" id="start">${icon('play')} ${viewedId() ? 'Resume Conversation' : 'Start Conversation'}</button>
          ${viewedId() ? '<button class="btn lg" id="fresh">New Conversation</button>' : ''}`}
        <button class="btn lg ghost" id="choose">${icon('edit')} Manage Avatars</button>
      </div>`}
      ${state.error && !draft ? `<div class="loading-line" style="color:var(--red)">${esc(state.error)}</div>` : ''}
    </div></div></div>`;
}

function pickerHtml(selection) {
  // every avatar, to choose who to talk with (solo: one; group: up to maxGroup)
  const chosen = selectedCast(selection);
  return `<div class="picker">${state.avatars.map(a => `<button class="pick ${chosen.includes(a.id) ? 'on' : ''}" data-pick="${esc(a.id)}" aria-pressed="${chosen.includes(a.id)}" title="${esc(a.name)}">
    <img src="${esc(a.portrait_url)}" alt=""><span>${esc(a.name)}</span></button>`).join('')}</div>`;
}

// a character's line shows from its first words heard, its text as they are heard (state.revealing: hidden, or the characters shown)
const shownLines = () => [...state.transcript.filter(entry => !state.revealing.get(entry.id)?.hidden), ...(state.saying ? [state.saying] : [])];
const emptyNoteHtml = () => `<div class="empty-note">${state.activity === 'studio' ? 'The dialogue will appear here as the actors speak.' : live() ? 'Say hello: hold the button or type below.' : 'The conversation shows here.'}</div>`;
const lineChars = entry => state.revealing.get(entry.id)?.chars ?? entry.text.length;
// the characters heard, then the rest of the word being said, invisible: the word takes its place on its line from its first letter (shown
// letter by letter, it was written at the end of a line, then moved to the next one once it no longer fitted)
const unsaidHtml = (text, chars) => { const rest = text.slice(chars).match(/^\S*/)[0]; return rest ? `<span class="unsaid">${esc(rest)}</span>` : ''; };
function showLine(bubble, entry, chars) {
  if (entry === state.saying) { bubble.innerHTML = sayingHtml(entry); return; }
  if (bubble.dataset.chars === String(chars) && (entry.role !== 'director' || bubble.textContent === entry.text)) return;
  bubble.dataset.chars = chars;
  bubble.innerHTML = esc(entry.text.slice(0, chars)) + unsaidHtml(entry.text, chars);
}

// The user's voice message while they say it. Each reading takes it from its start: the words that two of them agree on are settled,
// and stay so: a later correction of one of them changes it in its place.
const sayingHtml = entry => esc(entry.text.slice(0, entry.settled)) + `<span class="unsettled">${esc(entry.text.slice(entry.settled))}</span>`;
function showSaying(text) {
  const before = state.saying?.text.split(' ') ?? [], words = text.split(' ');
  const changed = words.findIndex((word, i) => word !== before[i]);
  const solid = Math.max(changed < 0 ? words.length : changed, state.saying?.solid ?? 0), settled = words.slice(0, solid).join(' ').length;
  state.saying = text ? { id: 'saying', role: 'user', name: (state.config.user_name || 'You') + ' · Transcribing…', text, solid, settled } : null;
  refreshTranscript();
}

function messageHtml(entry) {  // a message rises in once: drawn again (the page redrawn), it is "seen" and stays still
  const avatar = entry.avatar ? avatarById(entry.avatar) : null;
  const seen = state.seenLines.has(entry.id);
  state.seenLines.add(entry.id);
  const chars = lineChars(entry);
  if (entry.role === 'media') {
    return `<div class="msg ${seen ? 'seen' : ''}" data-id="${esc(entry.id)}">${avatar ? `<img src="${esc(avatar.portrait_url)}" alt="">` : ''}
      <div><div class="who">${entry.cutaway ? 'On stage · ' + Math.round(entry.seconds) + 's' : esc(entry.name)}</div><div class="chat-media">${tableHtml(entry.items, true)}</div></div></div>`;
  }
  return `<div class="msg ${entry.role === 'user' ? 'user' : entry.role === 'director' ? 'director' : entry.user_spoken ? 'performed' : ''} ${seen ? 'seen' : ''}" data-id="${esc(entry.id)}">${avatar ? `<img src="${esc(avatar.portrait_url)}" alt="">` : ''}
      <div><div class="who">${esc(entry.name)}${entry.user_spoken ? '<span class="play-you">You</span>' : ''}</div><div class="bubble-box"><div class="bubble" data-line="${esc(entry.id)}" data-chars="${chars}">${entry === state.saying ? sayingHtml(entry) : esc(entry.text.slice(0, chars)) + unsaidHtml(entry.text, chars)}</div>${replayLineHtml(entry)}</div></div></div>`;
}

const lineAudioUrl = (conversation, line) => `api/clips/${encodeURIComponent(conversation)}/${encodeURIComponent(line)}/audio`;
const wavLink = line => `<a class="line-extra" href="${lineAudioUrl(viewedId(), line)}" download>WAV</a>`;

function replayLineHtml(entry) {
  if (entry === state.saying) return '';
  const id = esc(entry.id);
  if (entry.role === 'user') {
    return `<button class="msg-replay msg-retry" data-replay-request="${id}" title="Replay this request for a new response" aria-label="Replay this request for a new response">${icon('replay')}</button>
      <button class="msg-replay msg-rewind" data-rewind="${id}" title="Rewind to before this request" aria-label="Rewind to before this request">${icon('rewind')}</button>`;
  }
  const corner = (action, position, image, title) =>
    `<button class="msg-replay ${position}" data-${action}="${id}" title="${title}" aria-label="${title}">${icon(image)}</button>`;
  const rewind = corner('play-rewind','msg-rewind','rewind','Rewind to before this line');
  if (entry.role === 'director') return `<div class="play-actions">${rewind}${corner('play-note','','edit','Edit direction')}</div>`;
  if ((theater() || state.viewing?.play) && entry.role === 'avatar') {
    if (playback.lines.has(entry.id) || !state.clips.some(c => c.id === entry.id)) return '';
    return `<div class="play-actions">
      ${corner('replay-line','','replay','Replay this line')}
      ${corner('play-retake','msg-retake','mic','Retake this line')}
      ${rewind}
      ${corner('play-delete','msg-delete','trash','Delete this dialogue')}
    </div>${options.wav ? wavLink(entry.id) : ''}
    ${corner('play-insert','msg-insert','plus','Insert dialogue or media after this line')}`;
  }
  return entry.role === 'avatar' && !playback.lines.has(entry.id) && state.clips.some(clip => clip.id === entry.id)
    ? `<button class="msg-replay" data-replay-line="${id}" title="Replay this line">${icon('replay')}</button>
      ${options.wav ? wavLink(entry.id) : ''}
      ${performing() ? `<button class="line-extra" data-retake="${id}">Retake</button>` : ''}` : '';
}

function replayLine(id) {
  const clip = state.clips.find(item => item.id === id);
  const tile = clip && document.querySelector(`.tile[data-avatar="${CSS.escape(clip.avatar)}"]`);
  if (tile) playClip(tile, id);
  else if (clip && (!live() || theater())) playClip(document.querySelector('.stage-wrap'), id);
  else toast('This line can be replayed with its character on screen.');
}

function transcriptHtml() {
  const shown = shownLines();
  // a conversation shown without a session ends with its export (the film icon above it is easy to miss)
  const exportButton = !live() && shown.length ? `<div class="export-cta"><button class="btn primary" data-export-cta aria-haspopup="dialog">${icon('film')} Export This Conversation</button></div>` : '';
  return shown.length ? shown.map(messageHtml).join('') + exportButton : emptyNoteHtml();
}

const SPEECH_CHARS_PER_SECOND = 15;  // the pace of a line's text while its speech's length is not known yet (never past REVEAL_GUESS of it)
const REVEAL_GUESS = 0.9;
let revealTimer = null;

function lineHeard(line) {  // its first words are heard: the line shows, its text follows its speech
  const reveal = state.revealing.get(line);
  if (!reveal?.hidden) return;
  const lag = state.lag;
  if (lag?.audioStart != null && lag.audioDelay == null && players[playback.lines.get(line)?.avatar]?.stream === lag.avatar_stream) {
    lag.audioDelay = (performance.now() - lag.audioStart) / 1000;
    refreshStatus();
  }
  reveal.hidden = false;
  refreshTranscript();
  if (!revealTimer) revealTimer = setInterval(revealLines, 50);
}

function lineAudio(line, seconds) {  // the length of a line's speech: its text ends with it (none made: whole now; a line never heard shows after it)
  state.lineSeconds[line] = seconds;
  playback.duration(line, seconds);
  if (playback.lines.has(line)) return;
  const show = () => { if (state.revealing.has(line)) { state.revealing.delete(line); refreshTranscript(); } };
  if (seconds < 0.05) show(); else setTimeout(show, (seconds + 15) * 1000);
}

function revealLines() {
  // each line shown so far: as many characters as the share of its speech heard (the last one with its last sound)
  const transcript = document.getElementById('transcript');
  const follow = transcript && atBottom(transcript);
  for (const [line, reveal] of [...state.revealing]) {
    if (reveal.hidden) continue;
    const entry = state.transcript.find(item => item.id === line);
    const player = players[reveal.avatar];
    if (!entry || !player) { state.revealing.delete(line); continue; }
    const played = player.linePlayed(line), seconds = entry.speech_seconds ?? state.lineSeconds[line], length = entry.text.length;
    const chars = seconds != null ? (played >= seconds - 0.03 ? length : Math.floor(length * played / seconds))
      : Math.min(Math.floor(played * SPEECH_CHARS_PER_SECOND), Math.floor(length * REVEAL_GUESS));
    if (chars <= reveal.chars) continue;
    reveal.chars = chars;
    const bubble = document.querySelector(`.bubble[data-line="${CSS.escape(line)}"]`);
    if (bubble) showLine(bubble, entry, chars);
    if (chars >= length) { state.revealing.delete(line); if (!playback.lines.has(line)) player.forgetLine(line); }
  }
  if (follow) transcript.scrollTop = transcript.scrollHeight;
  if (![...state.revealing.values()].some(reveal => !reveal.hidden)) { clearInterval(revealTimer); revealTimer = null; }
}

// Pause: the characters stop talking (the line being said, a group's talk on its own), everything stays loaded; Resume or speaking goes on
const pauseButtonHtml = () => state.session?.paused
  ? `<button class="btn small" id="pause" aria-label="Resume" title="Resume the conversation">${icon('play')}<span class="btn-text">Resume</span></button>`
  : `<button class="btn small" id="pause" aria-label="Pause" title="Pause: the characters stop talking, everything stays loaded">${icon('pause')}<span class="btn-text">Pause</span></button>`;

function refreshPause() {
  const slot = document.getElementById('pause-slot');
  if (!slot) return;
  slot.innerHTML = pauseButtonHtml();
  slot.querySelector('#pause').onclick = togglePause;
}

function applyPause(event) {
  if (!live() || event.conversation && event.conversation !== state.session.conversation ||
      event.pause_revision < state.session.pause_revision) return;
  if (event.pause_revision != null) state.session.pause_revision = event.pause_revision;
  if (event.paused === state.session.paused) return;
  state.session.paused = event.paused;
  setPlaybackPaused(event.paused);
  showCutaway();
  if (event.paused) { if (!theater()) microphone.pause(); takes?.suspendTake(); }
  refreshPause();
  refreshDirector();
  refreshStatus();
}

let changingPause = false;
async function togglePause() {
  if (changingPause || !live()) return;
  const paused = !state.session.paused;
  changingPause = true;
  if (paused && !theater()) microphone.pause();  // keep the visible words before another frame can end the message
  setPlaybackPaused(paused); // Resume on the user gesture, including browsers with autoplay restrictions.
  try {
    const reply = await call('POST', paused ? 'api/session/pause' : 'api/session/resume');
    applyPause({ paused, ...reply });
  } catch (error) {
    toast(error.message, 'error');
    await refreshState();
  } finally {
    changingPause = false;
    setPlaybackPaused(Boolean(live() && state.session.paused));
    microphone.sync();
  }
}

function phaseText(cast = castIds().map(avatarById).filter(Boolean)) {
  // what the avatar does: its name (the speaker's, else the cast's), then its action
  const queued = playback.lines.get(playback.first());
  if (queued && !state.session?.paused && state.status.phase !== 'ending') {
    const name = avatarById(queued.avatar)?.name || 'The avatar';
    return state.audible.has(queued.avatar) ? `${name} is speaking` : `Preparing ${name}…`;
  }
  const { phase, text } = state.status;
  if (theater() && ['thinking','hearing'].includes(phase) && text) return text;
  if (theater()?.phase === 'waiting' && phase === 'listening') return 'Ready for a line or direction';
  if (theater()?.phase === 'finished' && phase === 'listening') return 'Curtain call';
  if (theater()?.phase === 'playing' && !theater().cutaway && ['speaking','listening'].includes(phase)) {
    return theater().free_stage ? 'Playing' : `Playing Chapter ${theater().scene}`;
  }
  if (theater()?.cutaway && phase === 'listening') return 'On stage · ' + (theater().cutaway.kind === 'audio' ? 'Music' : theater().cutaway.kind === 'image' ? 'Image' : 'Video');
  if (performing() && phase === 'listening') return 'Ready for the next take';
  if (performing() && phase === 'hearing') return text;
  const who = cast.length > 1 ? cast.map(a => a.name).join(' & ') : cast[0]?.name || 'The avatar';
  const be = cast.length > 1 ? 'are' : 'is';
  const names = { idle: text === 'Session ended' ? `${who} left` : `${who} ${be} ready`, loading: `${who} ${be} getting ready: ${text || 'loading'}`, waking: `${who} ${be} waking up`, thinking: `${who} ${be} thinking`,
                  hearing: `${who} ${be} listening to you`, speaking: `${text || who} is speaking`, listening: text ? `${who}: ${text}` : `${who} ${be} listening: your turn`,
                  ending: `${who} ${be} leaving`, paused: theater() ? 'Paused' : `Paused: ${who} ${be} waiting (Resume, or speak)` };
  return names[phase] || `${who}: ${text || phase}`;
}

let inputClock = null;
function beginInput(silence = 0) {
  inputClock = { start: performance.now(), sent: Date.now() / 1000, silence };
  state.lag = null;
  refreshStatus();
  return inputClock.sent;
}

function answerTiming(event) {
  if (event.line_number != null) {
    const line = playback.lines.get(event.line);
    if (line) line.timing = event;
    if (playback.blocked(event.line)) return;
  }
  const clock = inputClock;
  if (clock && event.client_started !== clock.sent) return;
  state.lag = event;
  if (options.timing && clock) {
    event.audioStart = clock.start;
    event.silence = clock.silence;
  }
  refreshStatus();
  if ((!clock && event.line_number == null) || event.from == null) return;
  const player = Object.values(players).find(p => p.stream === event.avatar_stream);
  if (event.silence > 0) player?.whenSpoken(event.from, heard => {
    if (state.lag !== event || heard < clock.start || !options.timing) return;
    event.speechDelay = event.silence + (heard - clock.start) / 1000;
    refreshStatus();
  });
  player?.whenDrawn(event.from, (drawn, wait) => {
    if (state.lag !== event || inputClock !== clock || (clock && drawn < clock.start)) return;
    if (clock) event.displayed = (drawn - clock.start) / 1000;
    else event.wait = wait;
    inputClock = null;
    refreshStatus();
  });
}

async function playbackMargins(event, margins) {
  // Keep the diagnostic attached to its own line even if a new input cleared the live readout.
  const lag = event.timing?.diagnostic_id ? event.timing : state.lag;
  if (!lag || event.stream !== lag.avatar_stream || event.from !== lag.from) return;
  // The page can be on a different computer. Estimate the monotonic clock offset
  // using the shortest round trip, after playback so the probes never delay it.
  let best = Infinity;
  try {
    for (let i = 0; margins.received != null && i < 3; i++) {
      const before = performance.now() / 1000;
      const server = await call('GET', 'api/clock');
      const after = performance.now() / 1000;
      if (after - before >= best) continue;
      best = after - before;
      const offset = (before + after) / 2 - server;
      margins.delivery = margins.received - (event.published + offset);
    }
  } catch { /* arrival and display times use only the browser clock */ }
  if (lag.diagnostic_id) {
    const {wait, held, tightest, delivery} = margins;
    call('POST', 'api/diagnostic-playback', {id: lag.diagnostic_id, displayed: lag.displayed, wait, held, tightest, delivery, ...margins.trace,
      audio: lag.audioDelay, silence: lag.silence || undefined, speechDelay: lag.speechDelay}).catch(() => {});
  }
  if (lag !== state.lag) return;
  lag.margins = margins;
  refreshStatus();
}

function lagText() {
  if (!state.lag) return '';
  const parts = state.lag.parts || {};
  const labels = { ears: 'Hearing', mind: 'Thinking', prepare: 'Directions and avatar setup', voice: 'Voice',
    avatar: 'Face · first chunk' };
  const row = (label, seconds) => `<span class="lag-row"><span>${esc(label)}</span><b>${Math.round(seconds * 1000).toLocaleString()} ms</b></span>`;
  const breakdown = Object.entries(parts).map(([key, value]) => row(labels[key] || key, value)).join('');
  const drafts = (state.lag.drafts || []).map(d =>
    row((d.accepted ? 'Reused draft' : 'Discarded draft') + ' · ' + d.tokens + ' tokens', d.seconds) +
    (d.audio_seconds == null ? '' : row(d.audio_reused ? 'Reused speech' : 'Unused speech', d.audio_seconds)) +
    (d.video_seconds == null ? '' : row((d.video_reused ? 'Reused video work' : 'Unused video work') +
      (d.video_blocks && (!d.video_reused || d.video_pass_reused) ? ' · ' + d.video_blocks + ' blocks' : ''), d.video_seconds)) +
    (d.cancel_wait >= .001 ? row('Waiting to rewind', d.cancel_wait) : '') +
    (d.rewind == null ? '' : row('Checkpoint rewind', d.rewind))).join('');
  const phases = { prefill: 'Prompt processing', thought: 'Reasoning', statement: 'Response text', tool: 'Tool calls', other: 'Other overhead' };
  const thinking = Object.entries(state.lag.thinking_parts || {}).filter(([, part]) => part.tokens || part.seconds >= .001).map(([phase, part]) =>
    row((phases[phase] || phase) + (part.tokens ? ` · ${part.tokens.toLocaleString()} tokens` : ''), part.seconds)).join('');
  const setupLabels = {planning: 'Cast warmup and planning', gpu: 'Caption setup and GPU wait', encoding: 'Text encoding and cache lookup',
    speaker: 'Speaker stream warmup', handoff: 'Voice handoff'};
  const setup = Object.entries(state.lag.preparation_parts || {}).filter(([, seconds]) => seconds >= .001)
    .map(([key, seconds]) => row(setupLabels[key] || key, seconds)).join('');
  const reads = Object.entries(state.lag.direction_io || {}).filter(([key]) => key.endsWith(' MiB'))
    .map(([key, mb]) => `<span class="lag-row"><span>${esc(key.slice(0, -4))}</span><b>${Math.round(mb).toLocaleString()} MiB</b></span>`).join('');
  const stages = {
    feed: 'Waiting for speech samples', turn: 'Waiting for GPU', decoderState: 'Decoder state',
    audio: 'Audio features', speaker: 'Speaker and cache restore', directions: 'Directions',
    backboneLoad: 'Transformer preload', caption: 'Caption', references: 'References',
    step3: 'Pass 1 with audio and video cache', step2: 'Pass 2', step1: 'Pass 3', batch: 'Batched video passes',
    refinerLoad: 'Refiner preload', refine: 'Refinement', decode: 'Video decode', referenceFrame: 'Next reference frame',
    model: 'Video generation', pixels: 'Pixel transfer and overhead', publish: 'Output and publication',
  };
  const face = Object.entries(state.lag.face_parts || {}).filter(([, seconds]) => seconds >= .001);
  const detail = face.map(([key, seconds]) => row(stages[key] || key, seconds)).join('');
  const m = state.lag.margins;
  const playback = m ? `<strong>Playback · ${m.seconds.toFixed(2)} s of speech</strong>
      ${m.trace?.partial ? `Partial measurement · ${m.trace.drawn} of ${m.trace.frames} frames displayed` : ''}
      ${m.wait == null ? '' : row('Actual start buffer', m.wait)}
      ${m.adjustment ? row('Adjustment from past replies', m.adjustment) : ''}
      ${m.delivery == null ? '' : row('Last frame delivery (approx.)', Math.max(0, m.delivery))}
      ${m.held == null ? '' : row('Last frame arrival to display', m.held)}
      ${m.trace?.arrival == null ? '' : row('Tightest arrival margin', m.trace.arrival)}
      ${m.trace?.overrun == null ? '' : row('Playback overrun', Math.max(0, m.trace.overrun))}
      ${m.tightest == null ? '' : row('Tightest playback margin', m.tightest)}` : '';
  const chunk = (state.lag.first_chunk ?? state.lag.total).toFixed(1);
  const shown = state.lag.displayed;
  const first = state.lag.line_number == null ? 'First video in' : `Line ${state.lag.line_number} · first video in`;
  const text = shown == null ? `${first} <b>${chunk} s</b>` : `Answered in <b>${shown.toFixed(1)} s</b><span class="lag-chunk"> · first chunk ${chunk} s</span>`;
  return `<span class="lag-summary" tabindex="0" aria-controls="lag-detail">${text}</span>
    <span class="lag-detail" id="lag-detail" role="group" aria-labelledby="lag-title">
      <span class="lag-header"><strong id="lag-title">Response time · Live</strong>
        <button type="button" class="btn small lag-copy" aria-label="Copy response stats">${icon('copy')} Copy</button>
      </span>${breakdown}
      ${state.lag.silence ? row('Silence before sending', state.lag.silence) : ''}
      ${state.lag.audioDelay == null ? '' : row('Send to first audio (approx.)', state.lag.audioDelay)}
      ${state.lag.speechDelay == null ? '' : row('Speech end to audible reply (est.)', state.lag.speechDelay)}
      ${shown == null ? '' : row('Delivery and playback wait', Math.max(0, shown - state.lag.total))}
      ${state.lag.lead == null ? '' : `<span class="lag-estimate">${row('Initial buffer estimate', state.lag.lead)}</span>`}
      ${state.lag.forecast == null ? '' : row('Revised buffer estimate', state.lag.forecast)}
      ${state.lag.wait == null || m ? '' : row('Actual start buffer', state.lag.wait)}
      ${playback}
      ${drafts ? `<strong>Speculative replies</strong>${drafts}` : ''}
      ${thinking ? `<strong>Thinking breakdown</strong>${thinking}` : ''}
      ${setup ? `<strong>Preparation breakdown</strong>${setup}${reads}` : ''}
      ${detail ? `<strong>Face breakdown</strong>${detail}` : ''}
    </span>`;
}

async function copyLag(event) {
  const button = event.target.closest('.lag-copy');
  if (!button) return;
  // Copy the same snapshot the user sees, including rows below the fold.
  const lag = event.currentTarget;
  const lines = [lag.querySelector('.lag-summary').textContent];
  for (const item of lag.querySelectorAll('strong, .lag-row')) {
    if (item.matches('strong')) lines.push('', item.textContent);
    else lines.push(`  ${item.firstElementChild.textContent} — ${item.lastElementChild.textContent}`);
  }
  const text = lines.join('\n').replace(/[\u00a0\u202f]/g, ' ');
  if (event.detail) button.blur();  // A mouse click shouldn't keep the popup open after the pointer leaves.
  try {
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
    else {  // HTTP on a LAN has no Clipboard API.
      const field = document.createElement('textarea');
      field.value = text;
      field.style.cssText = 'position:fixed;left:-10000px;top:0';
      lag.append(field);
      try {
        field.select();
        if (!document.execCommand('copy')) throw new Error();
      } finally {
        if (!event.detail) button.focus({ preventScroll: true });
        field.remove();
      }
    }
    toast('Response stats copied.');
  } catch {
    toast('Could not copy the stats. Check clipboard permissions in your browser.', 'error');
  }
}

function refreshStatus() {
  if (!document.getElementById('stage-activity')) return;
  refreshDeepy();
  const loading = document.getElementById('loading-text');
  if (loading) loading.textContent = state.status.text || phaseText() || 'Starting';
  const lag = document.getElementById('lag');
  const markup = lagText();
  if (markup !== lag.lastMarkup) {
    const scroll = lag.querySelector('.lag-detail')?.scrollTop;
    const focused = lag.contains(document.activeElement);
    const copyFocused = focused && document.activeElement.matches('.lag-copy');
    lag.innerHTML = markup;
    lag.lastMarkup = markup;
    if (focused) lag.querySelector('.lag-summary')?.focus({ preventScroll: true });
    if (copyFocused) lag.querySelector('.lag-copy')?.focus({ preventScroll: true });
    if (scroll && lag.querySelector('.lag-detail')) lag.querySelector('.lag-detail').scrollTop = scroll;
  }
}

function refreshDeepy() {
  const bar = document.getElementById('stage-activity');
  if (!bar) return;
  bar.dataset.phase = state.status.phase;
  setActivity(bar, stageStatus());
  const stats = document.getElementById('live-stats');
  const value = liveStats();
  if (stats.textContent !== value) stats.textContent = value;
  if (stats.title !== state.stats) stats.title = state.stats;
  stats.hidden = !value;
}

function refreshReplayButtons() {
  // a tile gets its replay button with its first clip (the page is not drawn again: the live canvas keeps its frame)
  for (const tile of document.querySelectorAll('.tile')) {
    if (tile.querySelector('.replay-btn') || !state.clips.some(clip => clip.avatar === tile.dataset.avatar && !playback.lines.has(clip.id))) continue;
    tile.insertAdjacentHTML('beforeend', `<button class="replay-btn" data-replay="${esc(tile.dataset.avatar)}" title="Replay what was said">${icon('replay')}</button>`);
    bindReplay(tile);
  }
}

function bindReplay(root) {
  root.querySelectorAll('[data-replay]').forEach(button => button.onclick = (event) => {
    event.stopPropagation();
    state.menu = state.menu === `replay:${button.dataset.replay}` ? null : `replay:${button.dataset.replay}`;
    render();
  });
  root.querySelectorAll('[data-clip]').forEach(button => button.onclick = (event) => {
    event.stopPropagation();
    const tile = button.closest('.tile');
    state.menu = null;
    tile.querySelector('.replay-menu')?.remove();
    playClip(tile, button.dataset.clip);
  });
}

function playClip(tile, clipId) {
  // the line plays over the live picture, with its sound; closing it (or its end) brings the live picture back
  tile.querySelector('.replay')?.remove();
  const box = document.createElement('div');
  const voice = state.clips.find(clip => clip.id === clipId)?.video === false;
  box.className = voice ? 'replay voice' : 'replay';
  box.innerHTML = `<video src="api/clips/${encodeURIComponent(viewedId())}/${encodeURIComponent(clipId)}" autoplay playsinline></video>${voice ? '<canvas class="spectrum"></canvas>' : ''}
    <div class="replay-label">${icon('replay')} Replay</div><div class="replay-wait">Preparing the replay…</div><button class="btn small icon replay-close" title="Close the replay">${icon('x')}</button>`;
  const video = box.querySelector('video');
  video.onplaying = () => box.querySelector('.replay-wait')?.remove();  // (a line's first replay is made from its recording first)
  const wrap = tile.closest('.stage-wrap');
  wrap?.classList.add('replaying');  // (without a session, the start card steps aside meanwhile)
  let spectrum, context;
  const close = () => { spectrum?.stop(); context?.close(); box.remove(); if (!wrap?.querySelector('.replay')) wrap?.classList.remove('replaying'); };
  box.querySelector('.replay-close').onclick = (event) => { event.stopPropagation(); close(); };
  video.onended = close;
  video.onerror = () => { close(); toast('This line could not be replayed.', 'error'); };
  tile.append(box);
  if (!voice) return;
  context = new (window.AudioContext || window.webkitAudioContext)();  // its own: the conversation's stands still while paused
  const source = context.createMediaElementSource(video);
  source.connect(context.destination);
  spectrum = new Spectrum();
  spectrum.listen(source);
  const ids = castIds().includes(tile.dataset.avatar) ? castIds() : [tile.dataset.avatar];
  spectrum.show(box.querySelector('.spectrum'), voiceColors(ids.map(avatarById))[ids.indexOf(tile.dataset.avatar)]);
  spectrum.sound(true);
}

function refreshTranscript() {
  const transcript = document.getElementById('transcript');
  if (!transcript) return;
  const follow = atBottom(transcript);
  // in place: the messages shown stay (redrawn, they would all rise in again: the panel blinked white), new ones are added, changed texts
  // updated, the ones gone removed
  const shown = shownLines();
  if (!shown.length) { transcript.innerHTML = emptyNoteHtml(); return; }
  transcript.querySelector('.empty-note')?.remove();
  const existing = new Map([...transcript.querySelectorAll('.msg[data-id]')].map(element => [element.dataset.id, element]));
  let previous = null;
  for (const entry of shown) {
    let element = existing.get(entry.id);
    if (element) {
      existing.delete(entry.id);
      const bubble = element.querySelector('.bubble');
      if (bubble) {
        showLine(bubble, entry, lineChars(entry));
        if (!element.querySelector('.msg-replay, .play-actions')) bubble.insertAdjacentHTML('afterend', replayLineHtml(entry));  // (its clip came after it)
      }
    } else {
      const holder = document.createElement('div');
      holder.innerHTML = messageHtml(entry);
      element = holder.firstElementChild;
    }
    if (element.parentNode !== transcript || element.previousElementSibling !== previous) {
      if (previous) previous.after(element); else transcript.prepend(element);
    }
    previous = element;
  }
  existing.forEach(element => element.remove());
  if (follow) transcript.scrollTop = transcript.scrollHeight;
}

function refreshSpeaking() {  // the outline of the characters whose speech is heard (their players), not of the one the model makes speak
  document.querySelectorAll('.tile').forEach(tile => tile.classList.toggle('speaking', state.audible.has(tile.dataset.avatar)));
}

// ------------------------------------------------------------------------------------------------------------------------------ players

function preparePlayer(id, canvas = null) {
  let player = players[id];
  if (!player) {
    if (!canvas) {
      // Listen for the entrance while the outgoing cast is still playing.
      canvas = document.createElement('canvas');
      canvas.width = 0;
    }
    players[id] = player = new AvatarPlayer(canvas, null, playback);
    player.onSpeaking = speaking => { if (speaking) state.audible.add(id); else state.audible.delete(id); refreshSpeaking(); refreshStatus(); player.spectrum?.sound(speaking); };
    player.onLine = lineHeard;
    player.onMargins = playbackMargins;
  }
  player.voice = audioOnly();
  if (player.voice && !player.spectrum) {
    player.spectrum = new Spectrum();
    player.onSource = source => player.spectrum.listen(source);
  }
  const stream = state.streams[id];
  if (stream && !discardedStreams.has(stream)) connectStream(id, stream);
  return player;
}

function connectStream(id, stream, zoom, setupIdle) {
  const player = players[id], left = player.stream;
  player.connect(stream, state.presentFrom?.[stream], zoom, setupIdle);
  if (left && left !== stream) playback.leave(id, line => player.lineScheduled(line));
}

function syncStage() {
  const stage = document.getElementById('stage');
  if (!stage || !state.ready) return;
  const ids = stageIds();
  if (ids.join() !== stage.seats) changeCast();
  // Speakers whose lines are queued need their audio and JPEG sockets now.
  for (const id of theater().visible) if (!players[id]) preparePlayer(id);
}

function attachPlayers(cast, seats, reveal) {
  if (theater()) document.getElementById('stage').seats = cast.map(a => a.id).join();
  if (theater()) for (const [id, player] of Object.entries(players)) {
    if (cast.some(a => a.id === id) || theater().visible.includes(id) ||
        [...playback.lines.values()].some(line => line.stage?.includes(id))) continue;
    player.silence();
    player.close();
    player.dropSpare();
    delete players[id];
    // The run remains in RAM. Rejoin its stream on re-entry, starting at its newest picture.
  }
  for (const avatar of cast) {
    const tile = seats ? seats.find(el => el.dataset.seat === avatar.id)?.querySelector('.tile')
      : document.querySelector(`.tile[data-avatar="${CSS.escape(avatar.id)}"]`);
    if (!tile) continue;
    const canvas = tile.querySelector('canvas');
    const player = preparePlayer(avatar.id, audioOnly() ? null : canvas);
    if (audioOnly()) { tile.classList.add('live'); player.spectrum.show(canvas, voiceColors(cast)[cast.indexOf(avatar)]); continue; }
    const onFrame = () => {
      player.onFrame = null;
      tile.classList.add('live');
      reveal?.();
    };
    if (canvas !== player.canvas) {
      if (player.canvas.width) {
        canvas.width = player.canvas.width;
        canvas.height = player.canvas.height;
        canvas.getContext('2d').drawImage(player.canvas, 0, 0);
      }
      player.canvas = canvas;
      player.context2d = canvas.getContext('2d');
    }
    if (canvas.width) tile.classList.add('live');
    player.onFrame = canvas.width ? null : onFrame;
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ events

// Silence in a group starts with the last audible sample, even if Deepy is
// already back in soulmancer_listen. No per-frame messages and no polling.
let eventSocket, reportedPlayback;
function reportPlayback() {
  microphone.sync();
  if (performing()) {
    const button = document.getElementById('new-take');
    if (button) button.disabled = !state.ready || state.session.paused || state.status.phase !== 'listening' || playback.lines.size > 0;
  }
  if (eventSocket?.readyState !== 1) return;
  const active = playback.lines.size ? state.session?.conversation : '';
  const queued = theater() ? playback.lines.size : 0;
  if (reportedPlayback && reportedPlayback.active === active && reportedPlayback.queued === queued) return;
  reportedPlayback = {active, queued};
  eventSocket.send(JSON.stringify({ playing: active, queued }));
}

function listen() {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${scheme}://${location.host}${location.pathname.replace(/\/$/, '')}/api/events${new URL(import.meta.url).search}`);
  eventSocket = socket;
  reportedPlayback = null;
  socket.onopen = reportPlayback;
  socket.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (event.stream && discardedStreams.has(event.stream)) return;
    switch (event.type) {
      case undefined: case 'snapshot': applyState(event); if (!microphone.turn) state.saying = null; render(); break;
      case 'status': {
        state.status = { phase: event.phase, text: event.text || '' };
        if (event.phase === 'ending' || event.phase === 'idle') microphone.close();
        const ready = !state.ready && live() && READY_PHASES.includes(event.phase);  // the session is usable now: the start card goes
        if (ready) state.ready = true;
        if (event.phase === 'idle' || ready) refreshState(); else refreshStatus();
        break;
      }
      case 'transcript': {  // a new line (a character's waits for its first words heard), or a line cut off by the user (what it said: whole)
        const at = state.transcript.findIndex(entry => entry.id === event.id);
        if (at >= 0) { state.transcript[at] = event; state.revealing.delete(event.id); } else state.transcript.push(event);
        if (event.role === 'user' && state.saying) { state.saying = null; state.seenLines.add(event.id); }  // (in its place)
        if (at < 0 && event.role === 'avatar' && live()) {
          state.revealing.set(event.id, { hidden: true, chars: 0, avatar: event.avatar });
          playback.add(event.id, event.avatar);
          if (theater() && event.stage?.length) {
            Object.assign(playback.lines.get(event.id), { stage: event.stage, chapter: event.chapter, number: event.line_number });
            // The first speaking status can trigger an asynchronous page refresh.
            // Subscribe now so the first lead and PCM cannot fall into that gap.
            if (!players[event.avatar]) preparePlayer(event.avatar);
            syncStage();
          }
        }
        refreshTranscript(); break;
      }
      case 'line_audio': {
        const entry = event.speech_seconds == null ? null : state.transcript.find(e => e.id === event.id);
        if (entry) entry.speech_seconds = event.speech_seconds;
        lineAudio(event.id, event.seconds);
        break;
      }
      case 'speech_end': {
        const lag = state.lag;
        const timing = lag?.avatar_stream === event.stream && lag.from === event.from ? lag : null;
        Object.values(players).find(p => p.stream === event.stream)?.speechFinished(event, timing);
        break;
      }
      case 'playback_cut':
        for (const [id, stream] of Object.entries(event.streams)) discardStream(id, stream);
        for (const id of event.lines) { playback.lines.delete(id); state.revealing.delete(id); }
        state.clips = event.clips;
        refreshTranscript();
        refreshReplayButtons();
        refreshStatus();
        break;
      case 'transcript_removed':
        state.revealing.delete(event.id);
        playback.lines.delete(event.id);
        state.clips = state.clips.filter(clip => clip.id !== event.id);
        delete state.lineSeconds[event.id];
        state.transcript = state.transcript.filter(entry => entry.id !== event.id);
        refreshTranscript(); refreshReplayButtons(); break;
      case 'stream':
        state.streams[event.avatar] = event.stream;
        (state.presentFrom ??= {})[event.stream] = event.present_from;
        if (players[event.avatar]) connectStream(event.avatar, event.stream, event.zoom, event.setup_idle);
        break;
      case 'audio': players[event.avatar]?.play(event); break;
      case 'lead': {
        const lead = players[event.avatar]?.setLead(event);
        const row = playback.lines.get(event.line);
        if (row?.number && event.fps > 0) {
          state.renderStats = {line:event.line, text:`Line ${row.number} · ${event.fps.toFixed(1)} fps · ${event.lead.toFixed(1)} s buffer estimate`};
          if (lead != null && row.timing) row.timing.forecast = lead;
          if (lead != null && state.lag === row.timing && row.timing) refreshStatus();
          else refreshDeepy();
        }
        break;
      }
      case 'listening_samples': players[event.avatar]?.listeningSamples(event); return;
      case 'listening': players[event.avatar]?.listen(event); break;
      case 'idle': players[event.avatar]?.idle(event); break;
      case 'spare': players[event.avatar]?.captureSpare(event); break;
      case 'speaking': state.speaking = event.avatar; break;
      case 'timing': answerTiming(event); break;
      case 'deepy_chat': conversationPanel?.live(event); break;
      case 'deepy_finished':
        if (event.conversation === viewedId()) conversationPanel?.finished();
        break;
      case 'deepy':
        if (event.conversation === state.session?.conversation) {
          state.deepy = event;
          refreshDeepy();
        }
        break;
      case 'deepy_stats': state.stats = event.text || ''; refreshDeepy(); break;
      case 'clip': state.clips.push(event); refreshReplayButtons(); refreshTranscript(); break;
      case 'export': state.export = event; refreshExport(); break;
      case 'table': state.table[event.avatar] = event.items; refreshTable(event.avatar); break;
      case 'error': toast(event.text, 'error'); break;
      case 'theater':
        if (event.theater.phase === 'review' && (!live() || event.conversation !== state.session.conversation)) {
          // The socket beat both the start response and the session snapshot.
          refreshState();
          break;
        }
        if (event.conversation === state.session?.conversation) {
          const old = theater();
          if (old?.phase === 'review' && event.theater.revision < old.revision) break;
          state.session.theater = event.theater;
          if (old?.phase === 'review' && event.theater.phase !== 'review') document.getElementById('play-dialog')?.close();
          if (!state.ready || !old) render();
          else {
            const stage = document.getElementById('stage');
            stage.dataset.play = event.theater.phase;
            if (old.visible.join() !== event.theater.visible.join() || event.theater.phase === 'directing') syncStage();
            else if (['finished', 'waiting'].includes(event.theater.phase)) stage.reveal?.();
            refreshDirector();
            refreshStatus();
            showCutaway();
          }
        }
        break;
      case 'session': refreshState(); break;
      case 'transformer': state.transformerLoaded = event.loaded; refreshState(); break;
      case 'paused': applyPause(event); break;
      default: break;
    }
    reportPlayback();
  };
  socket.onclose = () => { microphone.close(); takes?.suspendTake(); setTimeout(listen, 2000); };
}

async function refreshState() {
  try { applyState(await call('GET', 'api/state')); render(); } catch (error) { toast(error.message, 'error'); }
}

// ------------------------------------------------------------------------------------------------------------------------------ controls

async function chooseActivity(mode) {
  if (state.ending) return;
  if (live()) {
    if (mode === (theater() ? 'studio' : 'avatar')) {
      if (mode === 'avatar') return openLivePicker();
      if (theater()?.phase === 'review') openPlay();
      return;
    }
    if (!await window.wangpConfirm({title:'Switch modes?', message:'This ends the current session. Its recording stays available.', confirmText:'Switch modes'})) return;
    state.nextActivity = mode;
    return endSession();
  }
  if (mode !== state.activity) {
    selectActivity(mode);
    state.viewing = state.menu = null;
    render();
  }
  if (mode === 'studio') {
    if (state.viewing) { state.viewing = null; render(); }
    return;
  }
  if (mode === 'avatar') {
    app.querySelectorAll('.replay-close').forEach(button => button.click());
    app.querySelector('#start-choices .picker')?.scrollTo(0, 0);
    document.querySelector('#start-mode [aria-selected=true]')?.focus({preventScroll:true});
    return;
  }
  document.querySelector('#activity .on')?.focus({preventScroll:true});
}

function bindConversationPanel() {
  const pane = document.getElementById('deepy-pane');
  conversationPanel = null;
  if (!pane) return;
  conversationPanel = mountConversation(pane, viewedId(), call, item=>openMedia(item,{root:document.getElementById('overlay-root')}));
  const tabs = app.querySelectorAll('.pane-tabs button');
  function select(index, focus) {
    state.chatOpen = index === 1;
    pane.parentElement.classList.toggle('showing-log', state.chatOpen);
    tabs.forEach((tab,i)=>{
      tab.setAttribute('aria-selected', String(i===index));
      tab.tabIndex = i === index ? 0 : -1;
    });
    if (focus) tabs[index].focus();
    pane.hidden = !state.chatOpen;
    conversationPanel?.visible(state.chatOpen);
  }
  tabs.forEach((tab,i)=>{
    tab.onclick = ()=>select(i);
    tab.onkeydown = e=>{
      if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
      e.preventDefault();
      select(e.key==='Home' ? 0 : e.key==='End' ? 1 : 1-i, true);
    };
  });
  select(state.chatOpen ? 1 : 0);
}

function bindPicker(root, draft = null) {
  const selection = draft || state.config;
  root.querySelectorAll('#session-framing button').forEach(button => button.onclick = () => {
    state.startFraming = button.dataset.framing || null;
    render();
    document.querySelector('#session-framing .on')?.focus({preventScroll: true});
  });
  bindCastTabs(root.querySelector('#start-mode'), mode => {
    if (draft) {
      draft.mode = mode;
      return openLivePicker(draft);
    }
    state.pendingCastMode = state.config.mode = mode;
    state.viewing = state.menu = null;
    render();
    document.getElementById('start-' + mode)?.focus({ preventScroll: true });
  });
  root.querySelectorAll('[data-pick]').forEach(button => button.onclick = () => {
    const id = button.dataset.pick;
    let value = id;
    if (selection.mode === 'group') {
      value = selection.group.includes(id) ? selection.group.filter(item => item !== id) : [...selection.group, id];
      if (!value.length) { toast('Pick at least one avatar for the group.'); return; }
      if (value.length > state.maxGroup) { toast(`At most ${state.maxGroup} avatars in a group.`); return; }
    }
    if (!draft) return updateConfig({ [selection.mode]: value });
    draft[draft.mode] = value;
    openLivePicker(draft, id);
  });
  root.querySelector('#choose').onclick = () => openEditor(draft);
}

function bind() {
  bindConversationPanel();
  document.getElementById('audio-only')?.addEventListener('click', toggleAudioOnly);
  const library = document.getElementById('studio-library');
  if (library) import('./studio.js').then(({bindStudio}) => {
    if (library.isConnected) return bindStudio(library, {state, call, esc, icon, toast, dayText, openPlay,
      start: startProduction, view: play => viewConversation(play.id,play),
      remove: async id => { applyState(await call('DELETE', 'api/conversations/' + encodeURIComponent(id))); render(); }});
  }).catch(error => toast(error.message, 'error'));
  document.getElementById('studio-resume')?.addEventListener('click', () =>
    startProduction(viewedId()).catch(error => toast(error.message,'error')));
  document.getElementById('play-review')?.addEventListener('click',()=>openPlay());
  document.getElementById('play-back')?.addEventListener('click',()=>{ state.viewing=null; render(); });
  document.getElementById('play-export')?.addEventListener('click',exportConversation);
  if (theater()) document.getElementById('cast').disabled = true;
  const lag = document.getElementById('lag');
  if (lag) {
    lag.addEventListener('click', copyLag);
    const position = () => {
      const right = lag.getBoundingClientRect().right;
      lag.style.setProperty('--shift', Math.max(0, Math.min(358, innerWidth-32) + 12 - right) + 'px');
    };
    lag.addEventListener('mouseenter', position);
    lag.addEventListener('focusin', position);
  }
  app.querySelectorAll('[data-activity]').forEach(button => button.onclick = () => chooseActivity(button.dataset.activity));
  app.querySelectorAll('[data-dismiss-advice]').forEach(button => button.onclick = () => {
    closedAdvice.add(state.startAdvice[button.dataset.dismissAdvice]);
    try { localStorage.setItem('soulmancer.advice', JSON.stringify([...closedAdvice])); } catch { /* keep it closed on this page */ }
    button.closest('.start-advice').remove();
  });
  if (app.querySelector('#start-mode')) bindPicker(app);
  document.getElementById('conversations').onclick = async (event) => {
    event.stopPropagation();
    if (state.menu === 'conversations') { state.menu = null; render(); return; }
    try { applyState(await call('GET', 'api/state')); } catch (error) { toast(error.message, 'error'); }  // the list as it is now
    state.menu = 'conversations';
    render();
  };
  app.querySelectorAll('[data-conversation]').forEach(button => button.onclick = async () => {
    state.menu = null;
    const cast = button.dataset.cast?.split(',');
    if (cast && [...cast].sort().join() !== [...state.config.group].sort().join()) await updateConfig({ group: cast });  // another group's: its characters first
    const id = button.dataset.conversation;
    if (live() || id === 'new') return start(id);
    viewConversation(id);
    render();
  });
  app.querySelectorAll('[data-delete-conversation]').forEach(button => button.onclick = async (event) => {
    event.stopPropagation();
    const production = state.viewing?.id === button.dataset.deleteConversation && state.viewing.play;
    const message = production ? 'Its recordings and workspace entry will also be removed.' :
      'Its memory and recordings will also be deleted. Deleting the last conversation with this cast removes its workspace entry.';
    if (!await window.wangpConfirm({ title: production ? 'Delete this production?' : 'Delete this conversation?', message, confirmText: 'Delete', danger: true })) return;
    try {
      applyState(await call('DELETE', `api/conversations/${encodeURIComponent(button.dataset.deleteConversation)}`));
      if (state.viewing?.id === button.dataset.deleteConversation) state.viewing = null;  // (the cast's latest is shown instead)
      render();
    } catch (error) { toast(error.message, 'error'); }
  });
  bindReplay(app);
  document.getElementById('cancel-start')?.addEventListener('click', endSession);  // (the dialogs' own Cancel buttons are id "cancel")
  document.getElementById('theme').onclick = () => {
    localStorage.setItem('soulmancer.theme', document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    applyTheme();
  };
  document.getElementById('cast').onclick = () => openEditor();
  document.getElementById('you').onclick = openYou;
  document.getElementById('guide').onclick = openGuide;
  document.getElementById('export').onclick = exportConversation;
  document.getElementById('transcript').addEventListener('click', (event) => {
    const button = event.target.closest('[data-replay-line]');
    if (button) replayLine(button.dataset.replayLine);
    for (const action of ['retake','rewind','insert','delete','note']) {
      const button = event.target.closest(`[data-play-${action}]`);
      if (button) return editPlayLine(button.getAttribute(`data-play-${action}`), action);
    }
    const retake = event.target.closest('[data-retake]');
    if (retake) openTake(state.transcript.find(e => e.id === retake.dataset.retake));
    const request = event.target.closest('[data-replay-request], [data-rewind]');
    if (request) revisitRequest(request.dataset.replayRequest || request.dataset.rewind, request.hasAttribute('data-replay-request'));
    if (event.target.closest('[data-export-cta]')) exportConversation();
  });
  bindExport();
  document.getElementById('settings').onclick = () => openSettings();
  app.querySelector('#start')?.addEventListener('click', () => start(state.viewing?.id || null));
  document.getElementById('fresh')?.addEventListener('click', () => start('new'));
  document.getElementById('end')?.addEventListener('click', endSession);
  document.getElementById('unload-transformer')?.addEventListener('click', async event => {
    if (live()) return endSession({ unload: true });
    const button = event.currentTarget;
    button.disabled = true;
    button.querySelector('.btn-text').textContent = 'Unloading…';
    try {
      await call('POST', 'api/transformer/unload');
      state.transformerLoaded = false;
      button.remove();
      toast('Vidu unloaded. Cached Deepy checkpoints cleared.');
    } catch (error) {
      toast(error.message, 'error');
      await refreshState();
    }
  });
  document.getElementById('pause')?.addEventListener('click', togglePause);
  if (state.activity === 'studio' && !live()) return;
  const text = document.getElementById('text');
  if (theater()) {
    for (const [id,mode] of [['new-take','type'],['studio-script','script'],['studio-audio','audio']]) {
      document.getElementById(id).onclick = () => openTake(null,mode);
    }
    document.getElementById('studio-auto').onchange = async event => {
      const field = event.target, form = new FormData();
      form.set('conversation', viewedId());
      form.set('enabled', String(field.checked));
      field.disabled = true;
      try {
        const response = await call('POST','api/studio/auto',form);
        if (theater() && viewedId() === form.get('conversation')) theater().auto_continue = response.auto_continue;
      } catch (error) { toast(error.message,'error'); }
      finally { refreshDirector(); }
    };
    text.oninput = () => { state.playText = text.value; };
    for (const button of document.querySelectorAll('[data-play-role]')) {
      button.onclick = () => { state.playRole = button.dataset.playRole; refreshDirector(); };
    }
    document.getElementById('play-continue').onclick = () => {
      const form = new FormData();
      form.set('edit','continue');
      directPlay(form, '').catch(error => toast(error.message,'error'));
    };
    refreshDirector();
  } else {
    text.addEventListener('input', typing);
    offerVoice(state.unsentWords);
    document.getElementById('insert-voice').onclick = () => {
      text.value += (text.value && !/\s$/.test(text.value) ? ' ' : '') + state.unsentWords;
      offerVoice();
      text.focus();
    };
    document.getElementById('discard-voice').onclick = () => offerVoice();
  }
  const send = async () => {
    const value = text.value.trim();
    if (!value) {
      if (!theater() && microphone.turn?.live?.text) microphone.sendNow();
      return;
    }
    if (theater()) {
      if (!directable()) return;
      const body = new FormData();
      body.set('text',value);
      try {
        await directPlay(body);
        state.playText = '';
        document.getElementById('text').value = '';
      } catch (error) { toast(error.message,'error'); }
      return;
    }
    const started = beginInput();
    text.value = '';
    const cursor = interruptPlayback();
    try { await call('POST', 'api/session/say', { text: value, started, playback: cursor, delivery: delivery() }); } catch (error) { toast(error.message, 'error'); }
  };
  document.getElementById('send').onclick = send;
  text.onkeydown = (event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send(); } };
  const talk = document.getElementById('talk');
  talk.onpointerdown = event => {
    if (event.button !== 0 || !event.isPrimary) return;
    event.preventDefault();
    talk.setPointerCapture(event.pointerId);
    startRecording(event.pointerId);
  };
  if (theater()) { refreshMicrophone(); return; }
  document.getElementById('mic-mode').onchange = event => {
    if (event.target.value === 'settings') {
      event.target.value = microphone.mode;
      return openSettings('Microphone');
    }
    if (event.target.value === 'interrupt' && options.soften) audioContext();
    microphone.select(event.target.value);
    refreshMicrophone();
  };
  microphone.sync();
  refreshMicrophone();
  document.getElementById('upload').onclick = () => document.getElementById('file').click();
  document.getElementById('file').onchange = async (event) => {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;
    const form = new FormData();
    form.append('started', String(beginInput()));
    form.append('file', file);
    form.append('delivery', delivery());
    form.append('text', text.value.trim());
    text.value = '';
    try { await interruptNow(); await call('POST', 'api/session/media', form); toast(`Shared ${file.name}`); } catch (error) { toast(error.message, 'error'); }
  };
}

function animateCut() {
  return state.config.idle_animation && !theater() && !performing() && !audioOnly();
}

function discardStream(id, stream) {
  if (!stream) return;
  discardedStreams.add(stream);
  if (players[id]?.stream === stream) players[id].discard(animateCut());
  if (state.streams[id] === stream) delete state.streams[id];
}

async function openTake(entry, mode='type') {
  if (!directable() || document.getElementById('new-take')?.disabled) return toast('Wait for playback to finish.');
  const session = state.session.conversation;
  try {
    takes ||= await import('./takes.js');
    if (session !== state.session?.conversation || !theater()) return;
    const draft = entry ? {} : takeDraft;
    if (!entry) {
      if (mode !== 'audio' || draft.mode !== 'voice') draft.mode = mode;
      draft.speaker = state.playRole || draft.speaker || theater().cast[0].id;
    }
    if (entry) {
      const {text, action} = entry.take || entry;
      Object.assign(draft,{speaker:entry.avatar, mode:'type', type:text, action});
      if (entry.recorded) {
        const response = await fetch(lineAudioUrl(session, entry.id));
        if (!response.ok) throw Error('Could not read the previous recording.');
        const file = new File([await response.blob()], 'take.wav', {type:'audio/wav'});
        if (session !== state.session?.conversation || !theater()) return;
        Object.assign(draft,{mode:'audio', audio:text, file});
      }
    }
    takes.editTake({root:document.getElementById('overlay-root'), cast:theater().cast, retake:!!entry, esc, draft,
      analyze:async (file, signal) => {
        const form = new FormData();
        form.set('conversation',session);
        form.set('file',file);
        const result = await call('POST','api/session/voice-script',form,signal);
        return result.text;
      },
      error:message=>toast(message,'error'), close:closeEditor, submit:async form => {
        form.set('conversation',session);
        if (!directable() || session !== viewedId()) throw Error('Wait for this stage to be ready.');
        if (entry) form.set('target', entry.id);
        const cursor = theater().queued?.length ? null : interruptPlayback();
        if (cursor) form.set('playback',JSON.stringify(cursor));
        if (!state.session.paused) form.set('started', String(beginInput()));
        await call('POST','api/session/perform',form);
        if (!entry && session === viewedId()) takeDraft = {};
      }});
  } catch (error) { toast(error.message,'error'); }
}

function playbackCursor() {
  const line = playback.first();
  if (!line || !state.session?.conversation) return null;
  const entry = state.transcript.find(e => e.id === line);
  const player = players[playback.lines.get(line).avatar];
  const played = player?.linePlayed(line) || 0;
  // Match the exact transcript substring already revealed, including non-BMP characters.
  const text = entry?.text || '';
  const chars = Array.from(text.slice(0, state.revealing.get(line)?.chars ?? text.length)).length;
  const frames = {};
  for (const { avatar } of playback.lines.values()) {
    const p = players[avatar];
    if (p?.displayed) frames[avatar] = p.displayed;
  }
  return { conversation: state.session.conversation, line, played, chars, frames };
}

function interruptPlayback() {
  const cursor = playbackCursor();
  if (!cursor) return null;
  for (const { avatar } of playback.lines.values()) discardStream(avatar, players[avatar]?.stream);
  playback.lines.clear();
  reportPlayback();
  return cursor;
}

async function interruptNow() {
  if (theater()) {
    if (state.session.paused || changingPause) return;
    const turn = microphone.turn;
    await togglePause();
    if (turn && state.session?.paused) turn.pausedForMic = state.session.pause_revision;
    return;
  }
  const turn = microphone.turn;
  if (turn && turn.key == null && microphone.mode === 'interrupt') {
    // Keep the reply intact while the microphone checks for words. Listening pictures
    // can run on their own clock without changing what the user actually heard.
    turn.playback = playbackCursor();
    if (turn.playback) {
      setPlaybackPaused(true);
      if (animateCut()) for (const player of Object.values(players)) player.previewCut();
    }
    return;
  }
  const cursor = interruptPlayback();
  if (cursor) await call('POST', 'api/session/interrupt', cursor);
}

async function endSession({ unload = false } = {}) {
  // at once: the button says so and takes no more clicks (the session then winds down for a few seconds before the page shows it ended)
  if (state.ending) return;
  state.ending = true;
  microphone.close();
  const button = document.getElementById('end');
  if (button) { button.disabled = true; button.querySelector('.btn-text').textContent = 'Ending…'; }
  const release = document.getElementById('unload-transformer');
  if (release) {
    release.disabled = true;
    if (unload) release.querySelector('.btn-text').textContent = 'Unloading…';
  }
  try { await call('POST', unload ? 'api/session/stop?unload=true' : 'api/session/stop'); } catch (error) { state.ending = false; state.nextActivity = null; render(); toast(error.message, 'error'); }
}

async function updateConfig(fields, pendingCastMode) {
  try {
    const data = await call('POST', 'api/config', fields);
    if (pendingCastMode) state.pendingCastMode = pendingCastMode;
    if (state.viewing?.selection && ('solo' in fields || 'group' in fields)) state.viewing = null;
    applyState(data);
    render();
    return true;
  }
  catch (error) { toast(error.message, 'error'); return false; }
}

async function revisitRequest(id, replay) {
  const dialog = document.getElementById('soulmancer-switch');
  const conversation = viewedId();
  if (!conversation || dialog.open || state.ending) return;
  const confirmed = await window.wangpConfirm({
    title: replay ? 'Replay this request?' : 'Rewind to before this request?',
    message: replay
      ? 'The avatars will answer again. This removes all messages and generated media after this request.'
      : 'This request, all later messages and their generated media will be removed. You can then enter a new request.',
    confirmText: replay ? 'Replay' : 'Rewind',
    danger: true,
  });
  if (!confirmed || conversation !== viewedId() || state.ending || dialog.open) return;
  document.getElementById('switch-title').textContent = replay ? 'Replaying request' : 'Rewinding conversation';
  dialog.oncancel = event => event.preventDefault();
  dialog.showModal();
  interruptPlayback();
  try {
    await start(conversation, replay ? { replay: id } : { rewind: id });
  } finally {
    dialog.close();
    document.getElementById('text')?.focus({ preventScroll: true });
  }
}

async function switchCast(selection) {
  const dialog = document.getElementById('soulmancer-switch');
  if (dialog.open || state.ending) return;
  const names = selectedCast(selection).map(id => avatarById(id).name);
  document.getElementById('switch-title').textContent = `Switching to ${names.join(' & ')}`;
  dialog.oncancel = event => event.preventDefault();
  dialog.showModal();
  try {
    await start(null, performing() ? {performance:true} : null, selection);
  } finally {
    dialog.close();
  }
}

// Before a session: the next one's choice. During one: the same conversation goes on the other way, its video model loaded or released.
async function toggleAudioOnly() {
  const on = document.getElementById('audio-only').getAttribute('aria-checked') !== 'true';
  const session = live() && state.session, dialog = document.getElementById('soulmancer-switch');
  if (dialog.open || state.ending || !await updateConfig({ video: !on })) return;
  if (!session) { document.getElementById('audio-only')?.focus({ preventScroll: true }); return; }
  document.getElementById('switch-title').textContent = on ? 'Switching to Audio Only' : 'Switching to Video';
  dialog.oncancel = event => event.preventDefault();
  dialog.showModal();
  interruptPlayback();
  try {
    await start(session.conversation, {}, { mode: session.mode, solo: session.cast[0], group: session.cast });  // ({}: with new players, as a rewind)
  } finally {
    dialog.close();
  }
}

async function start(conversation, revisit = null, selection = state.config) {
  // conversation: an id of the cast's, 'new', or null for its latest; a running session gives way (switching keeps the models loaded)
  audioContext();  // created on the click: the browser lets it play
  // Only the page starting the conversation opens its microphone. Rewinding or switching video keeps this session's choice.
  const sameConversation = live() && conversation === state.session.conversation;
  const micMode = sameConversation ? microphone.mode : options.micMode;
  state.error = '';
  state.transcript = [];
  state.clips = [];
  state.lag = null;
  inputClock = null;
  try {
    microphone.close({ resetLevels: !sameConversation });
    const framing = live() ? state.session.framing : state.startFraming;
    const data = await call('POST', 'api/session/start', { mode: selection.mode, cast: selectedCast(selection), conversation, framing, ...revisit });
    if (revisit) applyState({ session: null });
    applyState(data);
    state.status = { phase: 'loading', text: 'Starting' };
    state.ready = false;
    if (micMode && live() && !performing() && !theater()) microphone.select(micMode);
    render();
  } catch (error) {
    if (revisit) await refreshState();
    state.error = error.message;
    render();
    if (live() && state.ready) toast(error.message, 'error');
  }
}

// ------------------------------------------------------------------------------------------------------------------------------ microphone

const microphone = new Microphone({
  options,
  soften: suspected => softenPlayback(options.soften && microphone.mode === 'interrupt', suspected),
  meter: level => {  // -60 dB (a quiet room) to -10 dB (a loud voice)
    const loud = level > 0 ? (20 * Math.log10(level) + 60) / 50 : 0;
    document.getElementById('talk')?.style.setProperty('--level', Math.max(0, Math.min(1, loud)).toFixed(2));
  },
  available: () => live() && !theater() && !performing() && state.ready && !changingPause && !state.session.paused && !state.ending && !document.hidden && !state.hostHidden &&
    eventSocket?.readyState === 1 && !['ending', 'idle', 'paused'].includes(state.status.phase),
  gate: microphoneGate, update: refreshMicrophone, interrupt: interruptNow, typing, begin: beginInput, send: sendVoice,
  reads: () => !!state.session?.live_words, live: rate => new LiveWords(state.session.conversation, rate, showSaying,
    () => options.speculativeReplies && !theater() && microphoneGate() === 'listening' ? delivery() : null),
  recover: recoverVoice,
  releasePlayback: () => {
    for (const player of Object.values(players)) if (player.cut?.pending) player.endCut();
    if (!changingPause && !state.session?.paused) setPlaybackPaused(false);
  },
  error: message => toast(message, 'error'),
});

// An uncertain automatic reading should neither overwrite typing nor cover the microphone.
function offerVoice(words = '') {
  state.unsentWords = words;
  const row = document.getElementById('unsent-voice');
  if (!row) return;
  row.hidden = !words;
  const insert = document.getElementById('insert-voice');
  insert.textContent = words ? `Insert unsent words “${words}”` : '';
  insert.title = words;
}

function recoverVoice(text, paused = false, held = false) {
  const input = document.getElementById('text');
  if (!input || theater() || performing()) return;
  if (input.value || (!held && !/\s/.test(text.trim()))) return offerVoice(text);
  input.value = text;
  if (paused) toast('Unsent words saved in the message box. Review them before sending.');
  else if (held) toast('Voice message not sent. Review the draft and press Send to try again.', 'error');
}

// typing, or holding Talk: a group's silence (after which its characters talk on their own) starts again (at most every 2 s)
let typedAt = 0;
function typing() {
  if (!live() || Date.now() - typedAt < 2000) return;
  typedAt = Date.now();
  call('POST', 'api/session/typing').catch(() => {});
}

function microphoneGate() {
  if (!microphone.callbacks.available() || voicePreview || document.querySelector(
    '.replay, .modal-back, .wangp-confirm-backdrop, .wangp-app-player, dialog[open], #overlay-root:not(:empty)')) return 'blocked';
  if (state.audible.size) return 'playing';
  if (playback.lines.size) return 'queued';  // a reply to cut, but no sound to reject as echo
  // Once ready, Auto + Interrupt also listens while Deepy reloads or thinks.
  return microphone.mode === 'interrupt' || state.status.phase === 'listening' ? 'listening' : 'blocked';
}

function refreshMicrophone() {
  const selector = document.getElementById('mic-mode');
  if (!selector && !theater()) return;
  const { mode, turn, stream, request } = microphone;
  const soft = !!options.soften && mode === 'interrupt' && !!stream;
  if (soft !== !!state.soft) {
    state.soft = soft;
    softenPlayback(soft);
  }
  if (selector) selector.value = mode;
  const gate = microphoneGate();
  const armed = stream && (gate === 'listening' || (mode === 'interrupt' && gate !== 'blocked'));
  const talk = document.getElementById('talk');
  talk.classList.toggle('recording', !!turn && !turn.sent);
  talk.title = 'Hold to talk or press and hold Space';
  document.getElementById('talk-text').textContent = request ? 'Opening mic…' : turn?.sent ? 'Sending…'
    : turn?.recorder ? 'Release to send' : turn ? 'Hearing you…' : mode === 'manual' ? 'Hold to Talk'
    : armed ? 'Listening…' : stream ? 'Mic waiting' : 'Mic paused';
}

function startRecording(key) {
  if (theater() && !directable()) return;
  if (!live() || performing() || state.ending || document.hidden || state.hostHidden) return;
  if (microphone.mode !== 'manual' && !microphone.stream && !microphone.request) microphone.close();
  microphone.press(key);
}

async function sendVoice(blob, started, live) {
  const type = blob.type;
  const form = new FormData();
  form.append('file', blob, `voice.${type.includes('wav') ? 'wav' : type.includes('ogg') ? 'ogg' : type.includes('mp4') ? 'm4a' : 'webm'}`);
  form.append('started', String(started));
  form.append('conversation', state.session.conversation);
  form.append('delivery', delivery());
  const turn = microphone.turn, held = turn?.key != null;
  form.append('held', String(held));
  form.append('pause_revision', String(state.session.pause_revision ?? 0));
  if (turn?.playback) form.append('playback', JSON.stringify(turn.playback));
  if (microphone.mode === 'interrupt') form.append('thinking_grace_ms', options.thinkingDelay ?? '0');
  if (live) {
    form.append('message', live.id);
    form.append('samples', String(live.samples));
  }
  if (theater()) {
    const autoPause = microphone.turn?.pausedForMic;
    const actor = state.playRole || '';
    if (state.session.paused && autoPause == null) {
      // Show the words in the paused queue, including the selected character.
      const {text} = await call('POST', 'api/theater/transcribe', form);
      if (state.session?.conversation !== form.get('conversation')) return;
      form.delete('file');
      form.set('text', text);
    }
    await directPlay(form, actor);
    if (autoPause != null && state.session?.paused && autoPause === state.session.pause_revision) await togglePause();
    return;
  }
  let result;
  try {
    result = await call('POST', 'api/session/voice', form);
  } catch (error) {
    if (live?.text && (turn?.paused || turn === microphone.turn) && state.session?.conversation === form.get('conversation')) {
      recoverVoice(live.text, turn?.paused, held);
    }
    throw error;
  }
  if (state.session?.conversation !== form.get('conversation')) return;
  if (result.ignored) return '';
  if (result.unsent) { offerVoice(result.unsent); return ''; }
  // The HTTP response can beat the playback_cut event on the other socket.
  if (result.text && turn?.playback && playback.first() === turn.playback.line) interruptPlayback();
  if (result.draft != null || (turn?.paused && !result.text)) {
    const text = result.draft || live?.text;
    if (text) recoverVoice(text, true, held);
  } else if (!result.text && turn === microphone.turn && live?.text) recoverVoice(live.text, false, held);
  else if (!result.text && held) toast(`No voice from ${microphone.device ? `“${microphone.device}”` : 'your microphone'}. Check that it is on and that it is the one your browser should use.`, 'error');
  return result.text;
}

document.addEventListener('click', (event) => {  // a menu closes when the page is clicked elsewhere
  if (state.menu && !event.target.closest('.replay-menu, .conversations-menu, [data-replay], #conversations')) { state.menu = null; render(); }
});

document.addEventListener('keydown', (event) => {
  if (event.code === 'Escape' && options.cancel && microphone.turn && !microphone.turn.sent && !event.target.closest?.('dialog[open]')) {
    event.preventDefault();
    microphone.cancel();
    toast('Recording discarded.');
    return;
  }
  if (event.code !== 'Space' || event.repeat || event.target.closest?.('.wangp-app-player, [data-keep], .lag-copy, [contenteditable], select, button:not(#talk), input, textarea') || document.querySelector('.modal-back, .wangp-confirm-backdrop, dialog[open]')) return;
  event.preventDefault();
  startRecording('Space');
});
document.addEventListener('keyup', event => { if (event.code === 'Space') microphone.release('Space'); });
// A render may have replaced the button that captured the pointer.
window.addEventListener('pointerup', event => microphone.release(event.pointerId));
window.addEventListener('pointercancel', event => microphone.release(event.pointerId, true));
window.addEventListener('blur', () => { if (microphone.turn?.key != null) microphone.release(microphone.turn.key, true); });
window.addEventListener('pagehide', () => { microphone.close(); takes?.releaseTake(); });
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { microphone.stop(); takes?.suspendTake(); }
  else microphone.sync();
});

// ------------------------------------------------------------------------------------------------------------------------------ cast editor

function castSelection() {
  const draft = { mode: state.config.mode, solo: state.config.solo, group: [...state.config.group] };
  if (live()) {
    const {mode = state.config.mode, cast} = state.session;
    draft.mode = mode;
    draft[mode] = mode === 'group' ? [...cast] : cast[0];
  }
  return draft;
}

const castChanged = draft => draft.mode !== (state.session.mode || state.config.mode) || selectedCast(draft).join() !== state.session.cast.join();

// Keep the live stage, transcript and unsent message mounted while the user
// browses. Only an explicit switch hands the selection to the session API.
function openLivePicker(draft = castSelection(), picked = null) {
  if (!live() || state.ending || theater() || performing() || document.getElementById('soulmancer-switch').open) return;
  const root = document.getElementById('overlay-root');
  const scroll = root.querySelector('#start-choices .picker')?.scrollTop;
  root.innerHTML = startCardHtml(selectedCast(draft).map(avatarById).filter(Boolean), draft);
  app.inert = true;
  bindPicker(root, draft);
  const cancel = () => {
    closeEditor();
    app.querySelector('[data-activity=avatar]')?.focus({preventScroll:true});
  };
  root.querySelector('#live-picker').onkeydown = event => {
    if (event.key === 'Escape') cancel();
  };
  root.querySelector('#cancel')?.addEventListener('click', cancel);
  root.querySelector('#start').onclick = () => {
    if (!castChanged(draft)) return cancel();
    closeEditor();
    switchCast(draft);
  };
  root.querySelector('#start-choices .picker').scrollTop = scroll || 0;
  const focus = picked ? root.querySelector(`[data-pick="${CSS.escape(picked)}"]`) : root.querySelector('#start-mode [aria-selected=true]');
  focus?.focus({preventScroll:true});
}

function openEditor(picker = null) {
  if (state.ending || theater() || document.getElementById('soulmancer-switch').open) return;
  state.castDraft = picker ? { ...picker, group: [...picker.group], picker } : castSelection();
  state.editing = null;
  renderEditor();
}

let voicePreview = null;  // the voice sample playing in the avatar form, one at a time: {key, audio, button}

function stopVoicePreview() {
  if (!voicePreview) return;
  voicePreview.audio.pause();
  voicePreview.button.querySelector('svg').outerHTML = icon('play');
  voicePreview = null;
}

function playVoicePreview(key, url, button) {  // a click on the sample playing stops it
  const again = voicePreview?.key === key;
  stopVoicePreview();
  if (again || !url) return;
  const audio = new Audio(url), preview = voicePreview = { key, audio, button };
  button.querySelector('svg').outerHTML = icon('stop');
  const done = () => { if (voicePreview === preview) stopVoicePreview(); };
  audio.onended = done;
  audio.play().catch(done);
}

function closeEditor() {
  takes?.releaseTake();
  stopVoicePreview();
  document.getElementById('overlay-root').innerHTML = '';
  app.inert = false;
  state.castDraft = null;
  state.editing = null;
  state.settingsDraft = null;
}

// Presets are shortcuts for the existing settings. Keep mixed choices intact when opening the dialog.
const idlePresets = [
  { value: 'auto', label: 'Auto', kv: 'auto', scratch: 'auto',
    detail: 'On profiles 4 and 5 or below 12 GB of VRAM, moves the caches to RAM at full precision and releases temporary buffers. Otherwise keeps everything in VRAM.' },
  { value: 'keep', label: 'Keep in VRAM', kv: 'keep', scratch: 'keep',
    detail: 'Fastest resume for the same speaker. Leaves less VRAM for Deepy.' },
  { value: 'buffers', label: 'Release Temporary Buffers Only', kv: 'keep', scratch: 'release',
    detail: 'Frees working space without copying the caches to RAM. Soulmancer rebuilds the buffers when speech resumes.' },
  { value: 'bf16', label: 'Move to RAM (16-bit, Exact)', kv: 'bf16', scratch: 'release',
    detail: 'Releases temporary buffers and saves audio history, captions and image references in RAM at full precision.' },
  { value: 'int8', label: 'Move to RAM (INT8, Lossy)', kv: 'int8', scratch: 'release',
    detail: 'Frees the same VRAM as 16-bit. Uses about 47% less RAM and transfer bandwidth, with higher precision than Q4.' },
  { value: 'q4', label: 'Move to RAM (Q4, Lossy)', kv: 'q4', scratch: 'release',
    detail: 'Frees the same VRAM as 16-bit. Uses about 72% less RAM and transfers fewer bytes. It can change the next animation.' },
];

function idleSettings(preset) {
  return { idle_audio: preset.kv, idle_caption: preset.kv, idle_reference: preset.kv, idle_scratch: preset.scratch };
}

async function previewSettings() {
  const draft = state.settingsDraft;
  const revision = state.previewRevision = (state.previewRevision || 0) + 1;
  state.settingsPreview = { ...state.settingsPreview, deepy_ram_advice: '' };
  renderSettings();
  try {
    const choices = await call('POST', 'api/settings-preview', draft);
    if (state.settingsDraft === draft && state.previewRevision === revision) {
      state.settingsPreview = choices;
      renderSettings();
    }
  } catch (error) {
    if (state.settingsDraft === draft && state.previewRevision === revision) toast(error.message, 'error');
  }
}

async function openSettings(tab = 'General') {
  state.optionDraft = { ...options };
  state.settingsPreview = null;
  state.settingsTab = tab;
  state.settingsScroll = {};
  const config = state.config;
  const draft = state.settingsDraft = { resolution: config.resolution, idle_animation: config.idle_animation, voice_delivery: config.voice_delivery, memory: config.memory, while_working: config.while_working,
                          show_deepy_tab: config.show_deepy_tab,
                          kv_cache: config.kv_cache, memory_profile: config.memory_profile, weights: config.weights, text_encoder: config.text_encoder, upscaling: config.upscaling, upscaler: config.upscaler,
                          dlss_stabilize: config.dlss_stabilize, deepy_engine: config.deepy_engine, bonsai_reserved_ram: config.bonsai_reserved_ram, voice_weights: config.voice_weights };
  const preset = idlePresets.find(p => Object.entries(idleSettings(p)).every(([key, value]) => config[key] === value)) ?? idlePresets[0];
  state.idlePreset = preset.value;
  Object.assign(draft, idleSettings(preset));
  state.openNote = null;
  renderSettings();
  try {
    const memory = await call('GET', 'api/memory');
    if (state.settingsDraft === draft) { state.memory = memory; renderSettings(); }
  } catch (error) { toast(error.message, 'error'); }
}

function renderSettings() {
  const draft = state.settingsDraft;
  if (!draft) return;
  const root = document.getElementById('overlay-root');
  const body = root.querySelector('.settings-body');
  if (body) state.settingsScroll[body.dataset.tab] = body.scrollTop;
  const focused = root.contains(document.activeElement) ? document.activeElement : null;
  const segment = focused?.closest('.seg');
  const focusSelector = focused?.id ? '#' + focused.id : segment?.id ? '#' + segment.id + ' .on' : null;
  const hint = (text) => `<div class="muted" style="font-size:12px;margin-top:6px">${text}</div>`;
  const memory = state.memoryChoices.find(choice => choice.value === draft.memory);
  const preview = state.settingsPreview;
  const manualBonsai = ['bonsai_mtp', 'bonsai_no_mtp'].includes(draft.deepy_engine);
  const ramAdvice = preview?.deepy_ram_advice ?? state.deepyRamAdvice;
  const kvCaches = preview?.kv_caches ?? state.kvCaches;
  const profiles = preview?.memory_profiles ?? state.memoryProfiles;
  const upscalers = preview?.upscaler_choices ?? state.upscalerChoices;
  const upscaling = preview?.upscaling_choices ?? state.upscalingChoices;
  const encoders = preview?.text_encoder_choices ?? state.textEncoderChoices;
  const autoIdle = (preview?.idle_auto ?? state.idleAuto) === 'keep' ? 'Keep in VRAM' : 'Move to RAM (16-bit, Exact)';
  const waiting = idlePresets.map(p => p.value === 'auto' ? { ...p, label: 'Auto · ' + autoIdle } : p);
  const notes = state.memory.notes;
  const voices = preview?.voice_choices ?? state.voiceChoices;
  const tabs = ["General", "Microphone", "Performance"];
  const toggle = (id, label) => `<label class="row option-switch"><input type="checkbox" data-option="${id}">${label}</label>`;
  const selected = state.settingsTab;
  root.innerHTML = `<div class="modal-back"><div class="modal settings-modal ${root.querySelector('.modal') ? 'still' : ''}">
    <div class="modal-head"><h2>Settings</h2><div class="grow"></div><button class="btn ghost icon" id="close" aria-label="Close settings">${icon('x')}</button></div>
    <div class="settings-tabs" role="tablist" aria-label="Settings">
      ${tabs.map(name => `<button role="tab" id="tab-${name}" aria-controls="panel-${name}" aria-selected="${selected === name}" tabindex="${selected === name ? 0 : -1}">${name}</button>`).join('')}
    </div>
    <div class="modal-body settings-body" data-tab="${selected}">
      <section role="tabpanel" id="panel-General" aria-labelledby="tab-General" ${selected === 'General' ? '' : 'hidden'}>
        <div class="section-title">Avatar</div>
        <label class="row option-switch"><input type="checkbox" id="show-deepy-tab" ${draft.show_deepy_tab ? 'checked' : ''}>Show Deepy chat tab</label>
        <div class="field"><div class="label">Idle Animation</div><div class="seg" id="idle">${[['On', true], ['Off', false]].map(([label, value]) => `<button data-idle="${value}" class="${draft.idle_animation === value ? 'on' : ''}">${label}</button>`).join('')}</div>
          ${hint('While you talk, the avatar keeps moving and blinking (On) or holds its last picture (Off).')}</div>
        <div class="field"><div class="label">When You Speak While Deepy Works</div><div class="seg" id="while-working">${state.whileWorkingChoices.map(c => `<button data-working="${esc(c.value)}" class="${draft.while_working === c.value ? 'on' : ''}">${esc(c.label)}</button>`).join('')}</div>
          ${hint(esc(state.whileWorkingChoices.find(choice => choice.value === draft.while_working)?.detail || ''))}</div>
        <div class="section-title">Memory</div>
        <div class="field"><div class="label">Between Conversations</div><div class="seg" id="memory">${state.memoryChoices.map(c => `<button data-memory="${esc(c.value)}" class="${draft.memory === c.value ? 'on' : ''}">${esc(c.label)}</button>`).join('')}</div>
          ${hint(esc(memory?.detail || '') + (draft.memory === 'deepy' && !state.memory.deepy_shared ? ' <b>Shared memory is off there now: the characters remember nothing across conversations until you turn it on.</b>' : '')
                 + ' Each conversation keeps its own notes in any case. A change applies from Deepy\'s next request.')}</div>
        <div class="field"><div class="label">Avatars' Notes</div>
          ${notes.length ? `<div class="notes">${notes.map(note => `<div class="note"><button class="what" data-note="${esc(note.name)}">${esc(note.summary || note.name)}</button>
              <button class="btn small ghost icon" data-forget="${esc(note.name)}" title="Forget this note">${icon('trash')}</button>
              ${state.openNote?.name === note.name ? `<pre>${esc(state.openNote.text)}</pre>` : ''}</div>`).join('')}</div>
            <div class="row" style="margin-top:8px"><button class="btn small danger" id="forget-all">${icon('trash')} Forget Everything</button><span class="muted" style="font-size:12px">Click a note to read it.</span></div>`
            : hint('No notes yet: with Avatars\' Memory on, the characters write here what they learn about you.')}</div>
      </section>
      <section role="tabpanel" id="panel-Microphone" aria-labelledby="tab-Microphone" ${selected === 'Microphone' ? '' : 'hidden'}>
        <div class="section-title">Voice Messages</div>
        <div class="field"><label class="label" for="default-mic-mode">Default Recording Mode</label>
          <select class="select" id="default-mic-mode" data-option="micMode">${micModeOptions}</select>
          ${hint('Applies to conversations you start in this browser. Automatic modes open the microphone when the session is ready. You can change modes beside Hold to Talk.')}</div>
        <div class="field"><div class="label">Voice Delivery Cues</div><div class="seg" id="delivery">${[['On', true], ['Off', false]].map(([label, value]) => `<button data-delivery="${value}" class="${draft.voice_delivery === value ? 'on' : ''}">${label}</button>`).join('')}</div>
          ${hint('After a few microphone messages, describe changes in pace, volume or pitch to Deepy, including a remote agent if selected.')}</div>
        ${toggle('cancel', 'Escape cancels an unsent recording')}
        <div class="section-title">Automatic Listening</div>
        <div class="field"><label class="label" for="background-voices">Background Voice Filter</label>
          <select class="select" id="background-voices" data-option="backgroundVoices">
            <option value="">Automatic</option><option value="strong">Strong</option><option value="off">Off</option>
          </select>
          ${hint('Learns your speaking volume from recent messages. Use Strong if quieter voices interrupt you, or Off to pick up soft speech. Hold to Talk once to reset the level.')}</div>
        <div class="field"><label class="label" for="endpoint">Pause Before Sending</label>
          <select class="select" id="endpoint" data-option="endpoint">${Object.entries(endpoints).map(([id, title]) => `<option value="${id}">${title}</option>`).join('')}</select>
          ${hint('Adaptive waits 480 ms to 1 second based on how long you speak and pause. Applies to Auto Listen and Auto + Interrupt.')}</div>
        ${toggle('speculativeReplies', 'Speculative Replies')}
          ${hint('With live transcription and local Deepy, prepare the reply, speech and first video chunk during pauses in either automatic mode. Playback waits for confirmation. Speaking again discards the work and uses extra GPU time.')}
        <div class="section-title">Auto + Interrupt</div>
        <div class="field"><label class="label" for="thinking-delay">Interrupt Deepy’s Thinking</label>
          <select class="select" id="thinking-delay" data-option="thinkingDelay">${Object.entries(thinkingDelays).map(([id, title]) => `<option value="${id}">${title}</option>`).join('')}</select>
          ${hint('Once your message is transcribed, stop Deepy immediately or give it a little time to finish its current thought. Playback still stops as soon as speech is detected.')}</div>
        ${toggle('soften', 'Lower playback volume while checking for an interruption')}
        <div class="field"><label class="label" for="interruption">Speech Needed to Interrupt</label>
          <select class="select" id="interruption" data-option="interruption">
            <option value="">Standard</option><option value="gaps">Allow short gaps</option><option value="sustained">Ignore brief sounds</option>
          </select>
          ${hint('Allow short gaps to catch speech with pauses between syllables. Ignoring brief sounds may also skip short commands like “stop”.')}</div>
      </section>
      <section role="tabpanel" id="panel-Performance" aria-labelledby="tab-Performance" ${selected === 'Performance' ? '' : 'hidden'}>
        <button type="button" data-performance-diagnostics="Soulmancer">Performance Diagnostics</button>
        ${toggle('timing', 'Show first audio and silence detection times under Answered in')}
        <div>${toggle('adaptiveLength', 'Shorten casual replies when video generation falls behind')}
          ${hint('Applies to characters with Standard reply length. Deepy can aim for under 25 words or about 12 on slower runs. Specific requests still take priority.')}</div>
        <div class="section-title">Video</div>
        <div class="settings-row">
          <div class="field"><div class="label">Video Quality</div><div class="seg" id="resolution">${state.resolutions.map(r => `<button data-res="${r}" class="${draft.resolution === r ? 'on' : ''}">${r}</button>`).join('')}</div>
            ${hint('480p answers fastest. Higher resolutions can fall behind real time.')}</div>
          <div class="field"><label class="label" for="upscaling">Rendering</label>${choiceSelect('upscaling', upscaling, draft.upscaling)}
            ${hint(esc(choiceDetail(upscaling, draft.upscaling)))}</div>
          <div class="field"><label class="label" for="upscaler">Upscaler</label>${choiceSelect('upscaler', upscalers, draft.upscaler)}
            ${hint(esc(choiceDetail(upscalers, draft.upscaler)))}</div>
          ${upscalers.some(item => item.value === 'dlss5' && item.active) ? `<div class="field">
            <label class="label"><input type="checkbox" id="dlss-stabilize" ${draft.dlss_stabilize ? 'checked' : ''}> Reduce DLSS Shimmer</label>
            ${hint('Reduces fine repeating grids before upscaling and shimmer in still areas afterwards. Uses extra CPU time.')}
          </div>` : ''}
        </div>
        <div class="section-title">Models</div>
        <div class="settings-row">
          <div class="field"><label class="label" for="weights">Avatar Weights</label>${choiceSelect('weights', state.weightsChoices, draft.weights)}
            ${hint(esc(choiceDetail(state.weightsChoices, draft.weights)) + ' Changing it unloads the avatar, loaded again at its next line (new weights download the first time).')}</div>
          <div class="field"><label class="label" for="text_encoder">Text Encoder</label>${choiceSelect('text_encoder', encoders, draft.text_encoder)}
            ${hint(esc(choiceDetail(encoders, draft.text_encoder)) + ' Changing it unloads the avatar, loaded again at its next line (a new encoder downloads the first time).')}</div>
        </div>
        <div class="settings-row">
          <div class="field"><label class="label" for="voice_weights">ZONOS Voice Weights</label>${choiceSelect('voice_weights', voices, draft.voice_weights)}
            ${hint(esc(choiceDetail(voices, draft.voice_weights)) + ' The selected weights download on first use. Both 4-bit options save about 600 MiB of RAM and VRAM. Pronunciation and timing can change. Applies when you start or reopen Soulmancer.')}</div>
          <div class="field"><label class="label" for="deepy_engine">Deepy Engine</label>${choiceSelect('deepy_engine', state.deepyEngineChoices, draft.deepy_engine)}
            ${hint(esc(choiceDetail(state.deepyEngineChoices, draft.deepy_engine)) + ' The numbers show Auto’s RAM cutoff and the suggested VRAM. Applies when you start or reopen Soulmancer. Other apps keep your usual engine.')}</div>
        </div>
        ${manualBonsai && state.bonsaiRamChoices ? `<div class="field">
          <label class="label" for="bonsai_reserved_ram">Keep Bonsai in Reserved RAM</label>${choiceSelect('bonsai_reserved_ram', state.bonsaiRamChoices, draft.bonsai_reserved_ram)}
          ${hint('Pin about 5.5 GiB of weights in system RAM to bring Bonsai back to VRAM faster after the avatar speaks. Applies only to Soulmancer when you start or reopen a conversation.')}
          ${ramAdvice ? hint(esc(ramAdvice)) : ''}
        </div>` : ''}
        <div class="section-title">GPU Memory</div>
        <div class="settings-row">
          <div class="field"><label class="label" for="kv-cache">Video KV Cache</label>${choiceSelect('kv-cache', kvCaches, draft.kv_cache)}
            ${hint(esc(choiceDetail(kvCaches, draft.kv_cache)))}</div>
          <div class="field"><div class="label">Avatar Memory Profile</div><select class="select" id="memory-profile">${profiles.map(p => `<option value="${p.value}" ${String(draft.memory_profile) === String(p.value) ? 'selected' : ''}>${esc(p.value === 'auto' ? p.label.split(',')[0] : p.label.split(':')[0])}</option>`).join('')}</select>
            ${hint(esc(labelDetail(profiles, draft.memory_profile).replace(/([^.])$/, '$1.')) + ' Changing it unloads the avatar, loaded again at its next line.')}</div>
        </div>
        <div class="field"><label class="label" for="idle-preset">KV Cache While Waiting for Speech</label>${choiceSelect('idle-preset', waiting, state.idlePreset)}
          ${hint('Controls the audio, caption and image reference KV caches and temporary buffers. Video KV Cache is separate. ' + esc(choiceDetail(idlePresets, state.idlePreset)))}</div>
      </section>
    </div>
    <div class="modal-foot"><button class="btn ghost" id="cancel">Cancel</button><button class="btn primary" id="save">Done</button></div>
  </div></div>`;
  root.querySelector('.settings-body').scrollTop = state.settingsScroll[selected] || 0;
  if (focusSelector) root.querySelector(focusSelector)?.focus({ preventScroll: true });
  const switchTab = name => {
    if (name === selected) return;
    state.settingsTab = name;
    renderSettings();
    root.querySelector('#tab-' + name).focus({ preventScroll: true });
  };
  root.querySelectorAll('[role=tab]').forEach((button, index) => {
    button.onclick = () => switchTab(tabs[index]);
    button.onkeydown = event => {
      const target = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key];
      if (target == null) return;
      event.preventDefault();
      switchTab(tabs[(target + tabs.length) % tabs.length]);
    };
  });
  root.querySelector('#close').onclick = root.querySelector('#cancel').onclick = closeEditor;
  root.querySelectorAll('#resolution button').forEach(button => button.onclick = () => { draft.resolution = button.dataset.res; previewSettings(); });
  root.querySelectorAll('#idle button').forEach(button => button.onclick = () => { draft.idle_animation = button.dataset.idle === 'true'; renderSettings(); });
  root.querySelectorAll('#delivery button').forEach(button => button.onclick = () => { draft.voice_delivery = button.dataset.delivery === 'true'; renderSettings(); });
  root.querySelectorAll('#memory button').forEach(button => button.onclick = () => { draft.memory = button.dataset.memory; renderSettings(); });
  root.querySelectorAll('#while-working button').forEach(button => button.onclick = () => { draft.while_working = button.dataset.working; renderSettings(); });
  root.querySelector('#kv-cache').onchange = (event) => { draft.kv_cache = event.target.value; renderSettings(); };
  root.querySelector('#idle-preset').onchange = (event) => {
    state.idlePreset = event.target.value;
    const preset = idlePresets.find(p => p.value === state.idlePreset);
    Object.assign(draft, idleSettings(preset));
    renderSettings();
  };
  root.querySelector('#memory-profile').onchange = (event) => { draft.memory_profile = event.target.value === 'auto' ? 'auto' : Number(event.target.value); previewSettings(); };
  for (const name of ['weights', 'text_encoder', 'voice_weights', 'upscaling', 'upscaler', 'deepy_engine', 'bonsai_reserved_ram']) {
    root.querySelector(`#${name}`)?.addEventListener('change', event => { draft[name] = event.target.value; previewSettings(); });
  }
  root.querySelector('#dlss-stabilize')?.addEventListener('change', event => {
    draft.dlss_stabilize = event.target.checked;
  });
  root.querySelectorAll('[data-note]').forEach(button => button.onclick = async () => {
    const name = button.dataset.note;
    if (state.openNote?.name === name) { state.openNote = null; renderSettings(); return; }
    try { state.openNote = await call('GET', `api/memory/${encodeURIComponent(name)}`); renderSettings(); } catch (error) { toast(error.message, 'error'); }
  });
  root.querySelectorAll('[data-forget]').forEach(button => button.onclick = async () => {
    try { state.memory = await call('DELETE', `api/memory/${encodeURIComponent(button.dataset.forget)}`); renderSettings(); } catch (error) { toast(error.message, 'error'); }
  });
  root.querySelector('#forget-all')?.addEventListener('click', async () => {
    if (!await window.wangpConfirm({ title: 'Forget all notes?', message: 'The avatars will forget everything they noted about you.', confirmText: 'Forget', danger: true })) return;
    try { state.memory = await call('DELETE', 'api/memory'); state.openNote = null; renderSettings(); } catch (error) { toast(error.message, 'error'); }
  });
  root.querySelector('#show-deepy-tab').onchange = e=>draft.show_deepy_tab = e.target.checked;
  bindOptions(root, state.optionDraft);
  root.querySelector('#save').onclick = async () => {
    if (Object.keys(draft).some(key => draft[key] !== state.config[key])) {
      try { applyState(await call('POST', 'api/config', draft)); }
      catch (error) { return toast(error.message, 'error'); }
    }
    try { saveOptions(state.optionDraft); } catch { return toast('Allow local storage to save browser preferences.', 'error'); }
    closeEditor();
    render();
  };
}

function choiceSelect(id, choices, value) {
  const groups = new Map();
  for (const choice of choices) {
    if (!groups.has(choice.group)) groups.set(choice.group, []);
    groups.get(choice.group).push(choice);
  }
  const options = Array.from(groups, ([group, items]) => {
    const html = items.map(c => `<option value="${esc(c.value)}" ${c.disabled ? 'disabled' : ''} ${c.value === value ? 'selected' : ''}>${esc(c.label)}</option>`).join('');
    return group ? `<optgroup label="${esc(group)}">${html}</optgroup>` : html;
  }).join('');
  return `<select class="select" id="${id}">${options}</select>`;
}

function choiceDetail(choices, value) {
  return choices.find(choice => choice.value === value)?.detail || '';
}

function labelDetail(choices, value) {
  // a choice's label after its name (the part before its colon): its description
  const label = choices.find(choice => String(choice.value) === String(value))?.label || '';
  return label.includes(':') ? label.slice(label.indexOf(':') + 1).trim() : '';
}

const expressionLabels = { '': 'Character default', restrained: 'Restrained', expressive: 'Expressive', theatrical: 'Theatrical' };
const styleLabels = { '': 'Character default', warm: 'Warm', playful: 'Playful', professional: 'Professional', mysterious: 'Mysterious', sarcastic: 'Sarcastic', energetic: 'Energetic' };
const lengthLabels = { '': 'Standard', brief: 'Brief', natural: 'Natural', detailed: 'Detailed' };
const lengthHints = {
  '': 'Standard is the original target of 1–3 short sentences under 50 words.',
  brief: 'Brief asks for one short sentence.',
  natural: 'Natural asks for 1–3 sentences without a word target.',
  detailed: 'Detailed asks for 3–4 sentences with specifics, which can take longer to generate.',
};

function renderEditor() {
  const draft = state.castDraft;
  const root = document.getElementById('overlay-root');
  if (state.editing) { renderAvatarForm(root); return; }
  const chosen = selectedCast(draft);
  const switching = live() && !draft.picker && castChanged(draft);
  const scrolled = root.querySelector('.avatar-grid')?.scrollTop || 0;  // (a pick draws the window again: it stays where it was)
  root.innerHTML = `<div class="modal-back"><div class="modal cast-modal ${root.querySelector('.modal') ? 'still' : ''}" role="dialog" aria-modal="true" aria-labelledby="cast-title">
    <div class="modal-head"><h2 id="cast-title">Manage Avatars</h2>
      ${castTabsHtml(draft.mode, 'cast')}
      <button class="btn ghost icon" id="close" aria-label="Close">${icon('x')}</button></div>
    <div class="modal-body" role="tabpanel" id="cast-choices" aria-labelledby="cast-${draft.mode}">
      <div class="muted">Choose one avatar for Solo or up to ${state.maxGroup} for Group, in seating order. Edit a character’s name, personality, voice or portrait, or create your own.</div>
      <div class="avatar-grid">${state.avatars.map(avatar => {
        const order = chosen.indexOf(avatar.id);
        const voice = state.voices.find(v => v.id === avatar.voice);
        return `<div class="avatar-card ${order >= 0 ? 'chosen' : ''}" data-id="${esc(avatar.id)}">
          ${order >= 0 && draft.mode === 'group' ? `<div class="order">${order + 1}</div>` : ''}
          <button class="btn small icon edit" data-edit="${esc(avatar.id)}" title="Edit">${icon('edit')}</button>
          <img src="${esc(avatar.portrait_url)}" alt=""><div class="meta"><b>${esc(avatar.name)}</b><span>${esc(avatar.voice === 'sample' ? 'Own voice sample' : voice ? voice.label : '')}${avatar.builtin ? '' : ' · yours'}</span>
          ${avatar.expression ? `<div>${esc(expressionLabels[avatar.expression])}</div>` : ''}</div></div>`;
      }).join('')}<div class="avatar-card new" id="new-avatar"><div class="row" style="flex-direction:column">${icon('plus')}<span>New Avatar</span></div></div>
        <label class="avatar-card new" id="import-avatar" title="An avatar file (.zip) exported by this app: its portrait, voice and personality"><div class="row" style="flex-direction:column">${icon('import')}<span>Import Avatar</span></div><input type="file" id="import-file" accept=".zip,application/zip" class="hidden"></label></div>
    </div>
    <div class="modal-foot"><button class="btn ghost" id="cancel">Cancel</button><button class="btn primary" id="save">${switching ? 'Switch Cast' : 'Done'}</button></div>
  </div></div>`;
  root.querySelector('.avatar-grid').scrollTop = scrolled;
  const cancel = () => {
    closeEditor();
    if (draft.picker) openLivePicker(draft.picker);
  };
  root.querySelector('#close').onclick = root.querySelector('#cancel').onclick = cancel;
  root.querySelector('.cast-modal').onkeydown = event => {
    if (event.key === 'Escape') cancel();
  };
  root.querySelector('#draft-mode [aria-selected=true]').focus({ preventScroll: true });
  bindCastTabs(root.querySelector('#draft-mode'), mode => {
    draft.mode = mode;
    renderEditor();
  });
  root.querySelectorAll('.avatar-card[data-id]').forEach(card => card.onclick = (event) => {
    if (event.target.closest('[data-edit]')) return;
    const id = card.dataset.id;
    if (draft.mode === 'solo') draft.solo = id;
    else if (draft.group.includes(id)) draft.group = draft.group.filter(item => item !== id);
    else if (draft.group.length < state.maxGroup) draft.group.push(id);
    else toast(`A group has ${state.maxGroup} avatars at most.`);
    renderEditor();
  });
  root.querySelectorAll('[data-edit]').forEach(button => button.onclick = () => { state.editing = { ...avatarById(button.dataset.edit) }; renderEditor(); });
  root.querySelector('#new-avatar').onclick = () => {
    const first = state.avatars.find(a => a.builtin);
    state.editing = { id: '', name: '', personality: '', look: '', voice: state.voices[0]?.id, portrait_source: first.id, portrait_url: first.portrait_url, builtin: false };
    renderEditor();
  };
  root.querySelector('#import-file').onchange = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append('file', file);
    const card = root.querySelector('#import-avatar span');
    card.textContent = 'Importing…';
    try {
      const result = await call('POST', 'api/avatars/import', form);
      applyState(result);
      toast(`${result.avatar.name} imported`);
    } catch (error) { toast(error.message, 'error'); }
    renderEditor();
  };
  root.querySelector('#save').onclick = async () => {
    if (draft.mode === 'group' && !draft.group.length) { toast('Pick at least one avatar for the group.'); return; }
    if (live()) {
      closeEditor();
      if (draft.picker) return openLivePicker({mode:draft.mode, solo:draft.solo, group:draft.group});
      if (switching && !theater()) await switchCast(draft);
    } else if (await updateConfig({[draft.mode]: draft[draft.mode]}, draft.mode)) closeEditor();
  };
}

function renderAvatarForm(root) {
  const avatar = state.editing;
  const choice = (id, label, labels) => `<div class="field"><label class="label" for="${id}">${label}</label>
    ${choiceSelect(id, Object.entries(labels).map(([value, label]) => ({value, label})), avatar[id] || '')}</div>`;
  const builtins = state.avatars.filter(a => a.builtin);
  const groupSeat = avatar.builtin && state.castDraft.mode === 'group' ? state.castDraft.group.indexOf(avatar.id) : -1;
  root.innerHTML = `<div class="modal-back"><div class="modal ${root.querySelector('.modal') ? 'still' : ''}">
    <div class="modal-head"><h2>${avatar.id ? (avatar.builtin ? `Customize ${esc(avatar.name)}` : `Edit ${esc(avatar.name)}`) : 'New Avatar'}</h2><div class="grow"></div><button class="btn ghost icon" id="back">${icon('x')}</button></div>
    <div class="modal-body"><div class="editor">
      <div><label class="portrait" for="portrait-file" title="Use an image of your own"><img id="portrait-preview" src="${esc(avatar.portrait_url)}" alt=""><span class="change">${icon('edit')}Change Image</span></label>
        <div class="portrait-picks">${builtins.map(b => `<img src="${esc(b.portrait_url)}" data-source="${esc(b.id)}" class="${avatar.portrait_source === b.id || (avatar.builtin && avatar.id === b.id && !avatar.portrait_source) ? 'on' : ''}" title="${esc(b.name)}'s portrait" alt="">`).join('')}
          <label title="Your own image">${icon('plus')}<input type="file" id="portrait-file" accept="image/*" class="hidden"></label></div>
        <div class="muted sample-hint">Solo keeps the whole photo. Groups share a frame that may crop the edges.</div>
        <div class="field ${state.distantViews ? '' : 'hidden'}" style="margin-top:14px"><label for="framing" class="label">Framing</label>
          <select class="select" id="framing" aria-describedby="framing-hint"><option value="auto">Auto</option><option value="close">Close-Up</option><option value="body">Full Body</option></select>
          <div class="muted" id="framing-hint" style="font-size:12px;margin-top:8px"></div>
          <div style="display:flex;align-items:center;gap:6px;margin-top:8px">
            <img id="body-preview" alt="Full-body reference" class="hidden" style="width:39px;height:52px;object-fit:contain;border-radius:4px">
            <label class="btn ghost" for="body-file" id="body-label">Add Full-Body Image</label>
            <input id="body-file" class="hidden" type="file" accept="image/*">
            <button type="button" class="btn ghost icon" title="Remove uploaded full-body image" id="body-remove">${icon('x')}</button>
          </div>
        </div></div>
      <div style="display:flex;flex-direction:column;gap:14px">
        <div class="field"><div class="label">Name</div><input class="input" id="name" maxlength="40" value="${esc(avatar.name)}"></div>
        <div class="field"><div class="label">Personality</div><textarea class="textarea" id="personality" rows="7" aria-describedby="personality-count" placeholder="Who they are, how they talk, what they care about…">${esc(avatar.personality)}</textarea>
          <div class="muted sample-hint" id="personality-count" aria-live="polite"></div></div>
        <div><div class="settings-row character-choices">
          ${choice('speaking_style', 'Speaking style', styleLabels)}
          ${choice('expression', 'Expressiveness', expressionLabels)}
          ${choice('reply_length', 'Reply length', lengthLabels)}
        </div>
          <div class="muted sample-hint">These choices guide this character in solo and group conversations. <span id="length-hint" aria-live="polite"></span></div>
        </div>
        <div class="field"><div class="label">Look (optional)</div><input class="input" id="look" maxlength="300" placeholder="A short description of the portrait, for the other characters" value="${esc(avatar.look)}"></div>
        <div class="field"><div class="label">Voice</div><div class="voice-row">${state.voices.map(v => `<button data-voice="${v.id}" class="${avatar.voice === v.id ? 'on' : ''}">${icon('play')}${esc(v.label)}</button>`).join('')}</div>
          <div class="sample-row" id="sample-row"></div>
          <details id="voice-tools"><summary>Record or check a voice sample</summary><div id="sample-tools"></div></details>
          <div class="muted sample-hint">Or a voice of your own: 10 to 30 seconds of one person speaking clearly, without music (any audio file, 60 s at most are used). Use only a voice you have the right to use.</div></div>
        <div class="field"><div class="label">Color in Audio Only</div><div class="ring-color"><div class="tile voice"><canvas class="spectrum" id="ring" aria-hidden="true"></canvas></div>
          <div><div class="swatches" role="radiogroup" aria-label="Color in Audio Only"><button role="radio" data-color="" title="A color of its own in each group">Auto</button>${Object.entries(COLORS).map(([key, colors]) =>
            `<button role="radio" data-color="${key}" title="${key[0].toUpperCase() + key.slice(1)}" aria-label="${key[0].toUpperCase() + key.slice(1)}" style="background: linear-gradient(135deg, ${colors.join(', ')})"></button>`).join('')}<label title="Your own color">${icon('edit')}<input type="color" id="own-color" aria-label="Your own color"></label></div>
            <div class="muted sample-hint">The ring shown for this voice when a conversation is Audio Only.</div></div></div></div>
      </div></div>
      ${avatar.builtin ? `<div class="muted">A built-in avatar is saved as a new avatar of yours.${groupSeat >= 0 ? ' The copy takes its place in this group when you click Done.' : ''}</div>` : ''}
    </div>
    <div class="modal-foot">${avatar.id && !avatar.builtin ? `<button class="btn danger" id="delete">Delete</button>` : ''}${avatar.id ? `<a class="btn ghost" href="api/avatars/${encodeURIComponent(avatar.id)}/export" download title="Saves this avatar as it was last saved (portrait, voice and personality) in a .zip file, to import it elsewhere">${icon('keep')}Export</a>` : ''}<div class="grow"></div><button class="btn ghost" id="cancel">Back</button><button class="btn primary" id="save">Save Avatar</button></div>
  </div></div>`;
  let portraitFile = null, sampleFile = null, removeSample = false;
  const framing = root.querySelector('#framing'), preview = root.querySelector('#portrait-preview');
  let closeURL = avatar.close_url || avatar.portrait_url, bodyFile = null, removeBody = false;
  let bodyURL = avatar.body_url?.startsWith('api/') ? avatar.body_url : '';
  framing.value = avatar.framing || 'auto';
  const showFraming = () => {
    const source = avatar.portrait_source || (avatar.builtin ? avatar.id : '');
    const body = bodyURL || (!portraitFile && builtins.find(b => b.id === source)?.body_url);
    for (const option of framing.options) option.disabled = !body && option.value !== 'close';
    if (!body) framing.value = 'close';
    const wide = framing.value === 'body';
    preview.src = wide ? body : closeURL;
    preview.closest('label').htmlFor = wide ? 'body-file' : 'portrait-file';
    const bodyPreview = root.querySelector('#body-preview');
    bodyPreview.classList.toggle('hidden', !body || wide);
    if (body) bodyPreview.src = body;
    else bodyPreview.removeAttribute('src');
    root.querySelector('#body-remove').classList.toggle('hidden', !bodyURL);
    root.querySelector('#body-label').textContent = body ? 'Change Full-Body Image' : 'Add Full-Body Image';
    root.querySelector('#framing-hint').textContent = framing.value === 'auto' ? 'Use matching views of the same character. Deepy switches to full body for actions and back to close-up for conversation.' :
      wide ? 'Show the entire figure with space above the head and below the feet.' :
      'Use a front-facing portrait. Add a second image for full-body movement.';
  };
  framing.onchange = showFraming;
  root.querySelector('#body-file').onchange = event => {
    const file = event.target.files[0];
    if (!file) return;
    if (bodyFile) URL.revokeObjectURL(bodyURL);
    bodyFile = file;
    bodyURL = URL.createObjectURL(file);
    removeBody = false;
    framing.value = 'auto';
    showFraming();
  };
  root.querySelector('#body-remove').onclick = () => {
    if (bodyFile) URL.revokeObjectURL(bodyURL);
    bodyFile = null; bodyURL = ''; removeBody = true;
    root.querySelector('#body-file').value = '';
    framing.value = 'close';
    showFraming();
  };
  showFraming();
  const length = root.querySelector('#reply_length');
  length.setAttribute('aria-describedby', 'length-hint');
  const showLength = () => { root.querySelector('#length-hint').textContent = lengthHints[length.value]; };
  length.onchange = showLength;
  showLength();
  const personality = root.querySelector('#personality');  // no maxlength: a browser cuts a pasted text without saying so
  const showCount = () => {
    const count = [...personality.value.trim()].length, over = count - state.personalityChars, note = root.querySelector('#personality-count');
    note.textContent = `${count.toLocaleString('en-US')} / ${state.personalityChars.toLocaleString('en-US')} characters${over > 0 ? ` (${over.toLocaleString('en-US')} too many)` : ''}`;
    note.classList.toggle('over', over > 0);
    return over <= 0;
  };
  personality.oninput = showCount;
  showCount();
  const sampleUrl = () => sampleFile ? URL.createObjectURL(sampleFile) : (!removeSample && avatar.voice_sample_url) || '';
  const pickVoice = (id) => {
    avatar.voice = id;
    root.querySelectorAll('[data-voice]').forEach(other => other.classList.toggle('on', other.dataset.voice === id));
  };
  const refreshSample = () => {  // the sample's own voice button, then its controls: upload (or replace) and remove
    const url = sampleUrl();
    if (voicePreview?.key === 'sample') stopVoicePreview();
    root.querySelector('[data-voice="sample"]')?.remove();
    if (url) {
      const button = document.createElement('button');
      button.dataset.voice = 'sample';
      button.className = avatar.voice === 'sample' ? 'on' : '';
      button.innerHTML = `${icon('play')}Your Sample`;
      button.onclick = () => { pickVoice('sample'); playVoicePreview('sample', sampleUrl(), button); };
      root.querySelector('.voice-row').append(button);
    }
    const row = root.querySelector('#sample-row');
    row.innerHTML = `<label class="btn small">${icon('music')}${url ? 'Replace the Voice Sample' : 'Use a Voice Sample'}<input type="file" id="sample-file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm" class="hidden"></label>${url ? '<button class="btn small ghost" id="sample-remove">Remove the Sample</button>' : ''}`;
    row.querySelector('#sample-file').onchange = (event) => {
      sampleFile = event.target.files[0] || null;
      if (sampleFile) { removeSample = false; avatar.voice = 'sample'; refreshSample(); pickVoice('sample'); }
    };
    row.querySelector('#sample-remove')?.addEventListener('click', () => {
      sampleFile = null; removeSample = true;
      if (avatar.voice === 'sample') avatar.voice = state.voices[0]?.id;
      refreshSample(); pickVoice(avatar.voice);
    });
  };
  refreshSample();
  const voiceTools = root.querySelector('#voice-tools');
  voiceTools.ontoggle = async () => {
    if (!voiceTools.open) return takes?.suspendTake();
    if (voiceTools.querySelector('#sample-record')) return;
    takes ||= await import('./takes.js');
    if (!voiceTools.isConnected || !voiceTools.open) return;
    takes.sampleTools(root, file => {
      sampleFile = file; removeSample = false; avatar.voice = 'sample'; refreshSample(); pickVoice('sample');
    }, async () => sampleFile || (!removeSample && avatar.voice_sample_url ? (await fetch(avatar.voice_sample_url)).blob() : null),
    message => toast(message, 'error'));
  };
  const ring = new Spectrum(), ownColor = root.querySelector('#own-color');
  ring.values.set(ring.values.map((_, band) => .3 + .3 * Math.sin(band * .8 + 1) + .2 * Math.sin(band * 2.1)));  // a moment of speech
  ring.level = .55;
  const pickColor = (color) => {
    avatar.color = color;
    const own = color.startsWith('#');
    root.querySelectorAll('[data-color]').forEach(button => button.setAttribute('aria-checked', button.dataset.color === color));
    ownColor.parentElement.classList.toggle('on', own);
    ownColor.parentElement.style.background = own ? color : '';
    if (own) ownColor.value = color;
    ring.show(root.querySelector('#ring'), voiceColors([avatar])[0]);
  };
  root.querySelectorAll('[data-color]').forEach(button => button.onclick = () => pickColor(button.dataset.color));
  ownColor.value = '#ff3d81';
  ownColor.oninput = ownColor.onclick = () => pickColor(ownColor.value);
  pickColor(avatar.color || '');
  const back = () => {
    if (bodyFile) URL.revokeObjectURL(bodyURL);
    if (portraitFile) URL.revokeObjectURL(closeURL);
    takes?.releaseTake(); stopVoicePreview(); state.editing = null; renderEditor();
  };
  root.querySelector('#back').onclick = root.querySelector('#cancel').onclick = back;
  const resetPair = () => {
    if (bodyFile) URL.revokeObjectURL(bodyURL);
    bodyURL = ''; bodyFile = null;
    root.querySelector('#body-file').value = '';
  };
  root.querySelectorAll('[data-source]').forEach(img => img.onclick = () => {
    if (portraitFile || img.dataset.source !== (avatar.portrait_source || avatar.id)) resetPair();
    if (portraitFile) URL.revokeObjectURL(closeURL);
    avatar.portrait_source = img.dataset.source; portraitFile = null;
    closeURL = img.src; framing.value = 'auto'; showFraming();
    root.querySelectorAll('[data-source]').forEach(other => other.classList.toggle('on', other === img));
  });
  root.querySelector('#portrait-file').onchange = (event) => {
    if (!event.target.files[0]) return;
    resetPair();
    if (portraitFile) URL.revokeObjectURL(closeURL);
    portraitFile = event.target.files[0];
    closeURL = URL.createObjectURL(portraitFile); framing.value = 'close'; showFraming();
    root.querySelectorAll('[data-source]').forEach(other => other.classList.remove('on'));
  };
  root.querySelectorAll('[data-voice]:not([data-voice="sample"])').forEach(button => button.onclick = () => {
    pickVoice(button.dataset.voice);
    playVoicePreview(button.dataset.voice, `assets/voices/${button.dataset.voice}.mp3`, button);
  });
  root.querySelector('#delete')?.addEventListener('click', async () => {
    if (!await window.wangpConfirm({ title: 'Delete avatar?', message: `Delete ${avatar.name} from your cast?`, confirmText: 'Delete', danger: true })) return;
    try {
      applyState(await call('DELETE', `api/avatars/${encodeURIComponent(avatar.id)}`));
      for (const draft of [state.castDraft, state.castDraft.picker]) {
        if (!draft) continue;
        if (draft.solo === avatar.id) draft.solo = state.config.solo;
        draft.group = draft.group.filter(id => id !== avatar.id);
        if (!draft.group.length) draft.group = [...state.config.group];
      }
      back();
    } catch (error) { toast(error.message, 'error'); }
  });
  root.querySelector('#save').onclick = async () => {
    if (!showCount()) { toast(`Shorten the personality to ${state.personalityChars.toLocaleString('en-US')} characters or fewer.`, 'error'); personality.focus(); return; }
    const data = { id: avatar.builtin ? '' : avatar.id, name: root.querySelector('#name').value, personality: root.querySelector('#personality').value, look: root.querySelector('#look').value,
                   expression: root.querySelector('#expression').value, speaking_style: root.querySelector('#speaking_style').value, reply_length: root.querySelector('#reply_length').value,
                   voice: avatar.voice, color: avatar.color, portrait_source: portraitFile ? 'upload' : (avatar.portrait_source || (avatar.builtin ? avatar.id : '')), voice_sample: removeSample ? 'remove' : '' };
    const form = new FormData();
    if (portraitFile) form.append('portrait', portraitFile);
    if (state.distantViews) {
      if (bodyFile) form.append('body', bodyFile);
      data.framing = framing.value;
      if (removeBody) data.body = 'remove';
    }
    form.append('data', JSON.stringify(data));
    if (sampleFile) form.append('sample', sampleFile);
    const save = root.querySelector('#save');
    save.disabled = true;
    save.textContent = sampleFile ? 'Preparing the Voice…' : 'Saving…';
    try {
      const result = await call('POST', 'api/avatars', form);
      applyState(result);
      if (state.castDraft.mode === 'solo') state.castDraft.solo = result.avatar.id;
      if (groupSeat >= 0) state.castDraft.group[groupSeat] = result.avatar.id;
      toast(`${result.avatar.name} saved`);
      back();
    } catch (error) { toast(error.message, 'error'); save.disabled = false; save.textContent = 'Save Avatar'; }
  };
}

// ------------------------------------------------------------------------------------------------------------------------------ export

function exportHtml() {  // the conversation export running or last made (the server makes it: the page may be closed meanwhile)
  const job = state.export;
  if (!job || state.exportDismissed === job.conversation + job.state) return '';
  if (job.state === 'running') {
    return `<div class="export-strip"><span class="spinner"></span><span class="grow">${esc(job.text || 'Exporting')}… ${Math.round((job.progress || 0) * 100)}%</span>
      <button class="btn small ghost" id="export-cancel">Cancel</button></div>`;
  }
  if (job.state === 'done') {
    return `<div class="export-strip done">${icon('film')}<span class="grow">The video is ready</span>
      <button class="btn small primary" id="export-play" title="Play it here">${icon('play')}Play</button>
      ${job.subtitles ? `<a class="btn small" href="${esc(job.subtitles)}" download>SRT</a>` : ''}
      <a class="btn small" href="${esc(job.url)}?download=1" download title="Save it on this device">${icon('keep')}Download</a>
      <button class="btn small ghost icon" id="export-dismiss" title="Close">${icon('x')}</button></div>`;
  }
  if (job.state === 'error') return `<div class="export-strip error"><span class="grow">${esc(job.text)}</span><button class="btn small ghost icon" id="export-dismiss" title="Close">${icon('x')}</button></div>`;
  return '';
}

function refreshExport() {
  const slot = document.getElementById('export-slot');
  if (!slot) return;
  slot.innerHTML = exportHtml();
  bindExport();
}

function playExport() {  // the video in the media viewer, which can also keep it in the WanGP gallery or download it
  const job = state.export;
  const svg = (name) => `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
  openMedia({ kind: 'video', name: job.file, url: job.url }, { root: document.getElementById('overlay-root'), actions: [
    { label: 'Keep', title: 'Copy to my WanGP gallery', icon: svg('keep'), run: async (shown, button) => {
      button.disabled = true;
      try { await call('POST', `${job.url}/keep`); toast('The video is in your WanGP gallery.'); } catch (error) { toast(`Not copied: ${error.message}`, 'error'); }
      finally { button.disabled = false; }
    } },
    { label: 'Download', title: 'Save it on this device', icon: svg('import'), run: () => { const link = document.createElement('a'); link.href = `${job.url}?download=1`; link.download = job.file; link.click(); } }] });
}

function bindExport() {
  document.getElementById('export-play')?.addEventListener('click', playExport);
  document.getElementById('export-cancel')?.addEventListener('click', () => call('DELETE', 'api/export').catch(error => toast(error.message, 'error')));
  document.getElementById('export-dismiss')?.addEventListener('click', () => { state.exportDismissed = state.export.conversation + state.export.state; refreshExport(); });
}

function exportConversation() {
  const id = viewedId();
  if (!id) { toast('There is no conversation to export yet.'); return; }
  const dialog = document.createElement('dialog');
  dialog.id = 'export-dialog';
  const play = theater() || state.viewing?.play;
  const draft = play?.draft_video;
  dialog.setAttribute('aria-labelledby', 'export-title');
  const clips = state.clips.filter(clip => !playback.lines.has(clip.id));
  dialog.innerHTML = `<form>
    <div class="modal-head"><h2 id="export-title">Export ${play ? 'Production' : 'Conversation'}</h2><div class="grow"></div>
      <button type="button" class="btn ghost icon" aria-label="Close export">${icon('x')}</button></div>
    <div class="modal-body">
      <fieldset><legend class="label">Video layout</legend>
        <label><input type="radio" name="layout" value="chat" ${!options.clean ? 'checked autofocus' : ''}>
          <span><b>Cast and chat</b><small>Show the conversation beside the characters.</small></span></label>
        <label><input type="radio" name="layout" value="clean" ${options.clean ? 'checked autofocus' : ''}>
          <span><b>Cast only</b><small>Center the characters and hide chat, names and speaker outlines.</small></span></label>
      </fieldset>
      ${draft ? `<fieldset><legend class="label">Rendering</legend>
        <label><input type="radio" name="rendering" value="recorded" checked>
          <span><b>Use preview footage</b><small>Export the recorded performance as it is.</small></span></label>
        <label><input type="radio" name="rendering" value="ultra" ${live() && !['waiting','finished'].includes(play.phase) ? 'disabled' : ''}>
          <span><b>Re-render in Ultra</b><small>${live() && !['waiting','finished'].includes(play.phase) ? 'Wait for playback to finish, or open the saved production.' : (live() ? 'Ends this session. ' : '') + 'Rebuild video at 720p with refinement and 2× upscaling. Keeps the recorded voices. May take a long time.'}</small></span></label>
      </fieldset>` : ''}
      <label class="row"><input type="checkbox" name="subtitles" ${options.subtitles ? 'checked' : ''}>Create a separate subtitle file (SRT)</label>
      ${clips.length ? `<details><summary>Download individual lines (WAV)</summary>
        <label class="row"><input type="checkbox" name="wav" ${options.wav ? 'checked' : ''}>Show WAV shortcuts in chat</label>
        <div class="export-lines"></div></details>` : ''}
    </div>
    <div class="modal-foot"><button type="button" class="btn ghost" id="export-back">Cancel</button>
      <button type="submit" class="btn primary" id="export-submit">${icon('film')}Export Video</button></div>
  </form>`;
  const form = dialog.querySelector('form');
  const details = dialog.querySelector('details');
  if (details) form.elements.wav.onchange = event => {
    try { saveOptions({...options, wav:event.target.checked}); }
    catch {
      event.target.checked = !!options.wav;
      return toast('Allow local storage to save browser preferences.', 'error');
    }
    // A chat shortcut takes effect immediately, even when no video is being made.
    for (const replay of document.querySelectorAll('#transcript [data-replay-line]')) {
      if (options.wav) replay.insertAdjacentHTML('afterend', wavLink(replay.dataset.replayLine));
      else replay.parentElement.querySelector('a.line-extra')?.remove();
    }
  };
  if (details) details.ontoggle = () => {
    if (!details.open) return;
    details.ontoggle = null;
    details.querySelector('.export-lines').innerHTML = clips.map((clip, index) =>
      `<a href="${lineAudioUrl(id, clip.id)}" download><span>${index + 1}. ${esc(avatarById(clip.avatar)?.name)} · ${esc(clip.text || 'Recorded audio')}</span>${icon('keep')}</a>`).join('');
  };
  dialog.onclose = () => dialog.remove();
  dialog.onclick = event => {
    if (event.target === dialog || event.target.closest('button[type="button"]')) dialog.close();
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (!dialog.open) return;
    const clean = form.elements.layout.value === 'clean', subtitles = form.elements.subtitles.checked;
    dialog.close();
    if (viewedId() !== id) return toast('The conversation changed. Open Export again.');
    const query = new URLSearchParams({clean, subtitles});
    if (form.elements.rendering?.value === 'ultra') query.set('ultra','true');
    try {
      state.export = (await call('POST', `api/conversations/${encodeURIComponent(id)}/export?${query}`)).export;
      state.exportDismissed = null;
      refreshExport();
    } catch (error) { return toast(error.message, 'error'); }
    try { saveOptions({...options, clean, subtitles}); } catch { /* Export also works without local storage. */ }
  };
  document.getElementById('overlay-root').append(dialog);
  dialog.showModal();
}

// ------------------------------------------------------------------------------------------------------------------------------ about you

function openYou() {
  const you = state.you;
  const root = document.getElementById('overlay-root');
  let sampleFile = null, removeSample = false, voice = you.voice;
  root.innerHTML = `<div class="modal-back"><div class="modal ${root.querySelector('.modal') ? 'still' : ''}">
    <div class="modal-head"><h2>About You</h2><div class="grow"></div><button class="btn ghost icon" id="close">${icon('x')}</button></div>
    <div class="modal-body"><div style="display:flex;flex-direction:column;gap:14px">
      <div class="field"><div class="label">Your Name</div><input class="input" id="you-name" maxlength="40" placeholder="How the avatars call you" value="${esc(you.name)}"></div>
      <div class="field"><div class="label">About You (optional)</div><textarea class="textarea" id="you-about" maxlength="600" placeholder="A few words the characters know about you: what you do, what you like, how you like to be talked to…">${esc(you.about)}</textarea></div>
      <div class="field"><div class="label">Your Voice</div><div class="voice-row" id="you-voices"></div><div class="sample-row" id="sample-row"></div>
        <div class="muted sample-hint">The voice of the requests you typed, in the videos of your conversations (the Export button above the conversation). What you said aloud plays as you said it, and lends your voice to the typed requests of the same conversation. Or a sample of your own: 10 to 30 seconds of you speaking clearly, without music.</div></div>
    </div></div>
    <div class="modal-foot"><div class="grow"></div><button class="btn ghost" id="cancel">Cancel</button><button class="btn primary" id="save">Save</button></div>
  </div></div>`;
  const sampleUrl = () => sampleFile ? URL.createObjectURL(sampleFile) : (!removeSample && you.voice_sample_url) || '';
  const drawVoices = () => {
    const url = sampleUrl();
    if (voicePreview && !root.contains(voicePreview.button)) stopVoicePreview();
    const choices = [...state.userVoices.map(item => ({ id: item.id, label: item.label, url: `assets/voices/${item.id}.mp3` })), ...(url ? [{ id: 'sample', label: 'Your Sample', url }] : [])];
    if (voice === 'sample' && !url) voice = state.userVoices[0].id;
    const row = root.querySelector('#you-voices');
    row.innerHTML = choices.map(item => `<button data-voice="${esc(item.id)}" class="${voice === item.id ? 'on' : ''}">${icon('play')}${esc(item.label)}</button>`).join('');
    row.querySelectorAll('[data-voice]').forEach(button => button.onclick = () => {
      voice = button.dataset.voice;
      row.querySelectorAll('[data-voice]').forEach(other => other.classList.toggle('on', other === button));
      playVoicePreview(`you:${voice}`, choices.find(item => item.id === voice).url, button);
    });
    const samples = root.querySelector('#sample-row');
    samples.innerHTML = `<label class="btn small">${icon('music')}${url ? 'Replace the Voice Sample' : 'Use a Voice Sample'}<input type="file" id="you-sample" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm" class="hidden"></label>${url ? '<button class="btn small ghost" id="you-sample-remove">Remove the Sample</button>' : ''}`;
    samples.querySelector('#you-sample').onchange = (event) => {
      sampleFile = event.target.files[0] || null;
      if (sampleFile) { removeSample = false; voice = 'sample'; stopVoicePreview(); drawVoices(); }
    };
    samples.querySelector('#you-sample-remove')?.addEventListener('click', () => { sampleFile = null; removeSample = true; stopVoicePreview(); drawVoices(); });
  };
  drawVoices();
  root.querySelector('#close').onclick = root.querySelector('#cancel').onclick = closeEditor;
  root.querySelector('#save').onclick = async () => {
    const form = new FormData();
    form.append('data', JSON.stringify({ name: root.querySelector('#you-name').value, about: root.querySelector('#you-about').value, voice, voice_sample: removeSample ? 'remove' : '' }));
    if (sampleFile) form.append('sample', sampleFile);
    const save = root.querySelector('#save');
    save.disabled = true;
    save.textContent = 'Saving…';
    try { applyState(await call('POST', 'api/you', form)); closeEditor(); render(); toast('Saved: the characters use it from your next session.'); }
    catch (error) { toast(error.message, 'error'); save.disabled = false; save.textContent = 'Save'; }
  };
}

// ------------------------------------------------------------------------------------------------------------------------------ guide

// The Guide: the pages of docs/SOULMANCER.md, fetched when it first opens; a page title written in bold in another page links to it
const GUIDE_ICONS = { Overview: 'logo', Studio: 'film', 'Performing Your Own Lines': 'mic', 'Creating a Production': 'play', 'Starting a Conversation': 'play', 'Replaying and Exporting a Conversation': 'film', 'About You': 'user',
  'Showing Things to the Characters': 'clip', 'What the Characters Make for You': 'keep', 'The Cast': 'users', Settings: 'gear', 'Group Conversations': 'users',
  'How Fast It Answers': 'bolt', 'Getting the Best Speed from Your PC': 'chip', 'On a Phone': 'phone', 'Requirements and Limits': 'list' };
let guidePages = null;

async function openGuide() {
  if (!guidePages) { guidePages = call('GET', 'api/guide').then(result => result.pages); guidePages.catch(() => { guidePages = null; }); }  // (a failed fetch is tried again)
  let pages;
  try { pages = await guidePages; } catch (error) { toast(error.message, 'error'); return; }
  const root = document.getElementById('overlay-root');
  root.innerHTML = `<div class="modal-back guide-back"><div class="modal guide" role="dialog" aria-modal="true" aria-label="Soulmancer Guide">
    <div class="guide-head"><div class="brand-mark">${icon('logo')}</div><h2>Soulmancer Guide</h2><div class="grow"></div><button class="btn ghost icon" id="close" title="Close (Escape)">${icon('x')}</button></div>
    <div class="guide-body"><nav class="guide-nav">${pages.map((page, index) => `<button data-page="${index}">${icon(GUIDE_ICONS[page.title] || 'book')}<span>${esc(page.title)}</span></button>`).join('')}</nav>
      <article class="guide-page"></article></div></div></div>`;
  const back = root.querySelector('.guide-back'), article = root.querySelector('.guide-page');
  const show = (index) => {
    back.querySelectorAll('nav [data-page]').forEach(button => button.classList.toggle('on', +button.dataset.page === index));
    article.innerHTML = `<h2>${esc(pages[index].title)}</h2>${pages[index].html}`;
    article.querySelectorAll('strong').forEach(strong => {
      const target = pages.findIndex(page => page.title === strong.textContent);
      if (target >= 0 && target !== index) strong.outerHTML = `<a href="#" data-page="${target}">${strong.innerHTML}</a>`;
    });
    article.scrollTop = 0;
  };
  const close = () => { root.innerHTML = ''; document.removeEventListener('keydown', keys); };
  const keys = (event) => { if (event.key === 'Escape') close(); };
  back.addEventListener('click', (event) => {
    const page = event.target.closest('[data-page]');
    if (page) { event.preventDefault(); show(+page.dataset.page); }
    else if (event.target === back || event.target.closest('#close')) close();
  });
  document.addEventListener('keydown', keys);
  show(0);
}

// ------------------------------------------------------------------------------------------------------------------------------ tooltips

// the app's own tooltips, beside the element they explain: the browser's open under the pointer, which hides them
const tip = document.createElement('div');
tip.className = 'tip';
document.body.append(tip);
let tipTarget = null, tipTimer = null;

function hideTip() {
  clearTimeout(tipTimer);
  tipTarget = null;
  tip.classList.remove('on');
}

function showTip(element) {
  if (!element.isConnected) return;
  tip.textContent = element.dataset.tip;
  const box = element.getBoundingClientRect(), width = tip.offsetWidth, height = tip.offsetHeight;
  let x = box.left + box.width / 2 > innerWidth / 2 ? box.left - width - 10 : box.right + 10, y = box.top + box.height / 2 - height / 2;  // at its left on the right half
  if (x < 6 || x + width > innerWidth - 6) { x = Math.min(Math.max(6, box.left + box.width / 2 - width / 2), innerWidth - width - 6); y = box.bottom + 10; }  // no room beside it: below
  tip.style.left = `${x}px`;
  tip.style.top = `${Math.min(Math.max(6, y), innerHeight - height - 6)}px`;
  tip.classList.add('on');
}

document.addEventListener('pointerover', (event) => {
  const element = event.target.closest?.('[title], [data-tip]');
  if (element === tipTarget) return;
  hideTip();
  if (!element) return;
  if (element.hasAttribute('title')) {  // (the browser's tooltip off; an icon button keeps the text as its accessible name)
    element.dataset.tip = element.title;
    if (!element.textContent.trim() && !element.hasAttribute('aria-label')) element.setAttribute('aria-label', element.title);
    element.removeAttribute('title');
  }
  if (!element.dataset.tip) return;
  tipTarget = element;
  tipTimer = setTimeout(() => showTip(element), 350);
});
document.addEventListener('pointerdown', hideTip, true);
document.addEventListener('pointerleave', hideTip);
window.addEventListener('scroll', hideTip, true);

// ------------------------------------------------------------------------------------------------------------------------------ boot

window.addEventListener('message', (event) => {
  if (event.source !== window.parent || event.origin !== location.origin || !event.data?.wangpWebView) return;
  window.WanGPAppPlayer?.setHostVisible(event.data.wangpWebView === 'shown');
  state.hostHidden = event.data.wangpWebView !== 'shown';
  if (state.hostHidden) { microphone.stop(); takes?.suspendTake(); }
  else microphone.sync();
  if (event.data.wangpWebView === 'shown') applyTheme();
});

(async () => {
  try {
    applyState(await call('GET', 'api/state'));
    const conversation = location.hash.match(/^#\/conversation\/([\w-]+)$/)?.[1];
    if (conversation && !live()) await viewConversation(conversation, null, true);
    render();
    listen();
  }
  catch (error) { app.innerHTML = `<div class="boot"><div class="boot-text">${esc(error.message)}</div></div>`; }
})();
