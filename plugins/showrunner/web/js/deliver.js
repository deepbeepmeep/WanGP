// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Deliver: the assembled versions of the edit, what is left before the final cut, and the files to take away.
import { COMPARE_SEEK, bindCompareSeek } from './ui.js';
import { segments } from './sequencer.js';
import { askForFix, shotAt } from './fix.js';
import { state, actions } from './app.js';
import { api } from './api.js';
import { icon, esc, ago, formatDuration, formatTime, toast, pickFiles, h, confirmDialog, count, availability } from './ui.js';

export function mountDeliver(container) {
  let selected = null, compareWith = null, changes = null;
  const number = id => state.doc.deliverables.findIndex(item => item.id === id) + 1;  // versions are numbered in the order they were made
  let seen = null;
  let upscalers = null;  // WanGP's video upsamplers, read once
  function markSeen() {  // the next step stops asking to watch a version that is on this page, also one that arrives while it is open
    const latest = state.doc.deliverables.at(-1)?.id;
    if (!latest || latest === seen) return;
    seen = latest;
    try { localStorage.setItem(`sr.watched.${state.pid}`, latest); } catch { /* a convenience */ }
    actions.refreshDirector?.();
  }
  markSeen();
  const subtitles = new Map();  // each export's subtitles for the player: a WebVTT object URL, '' without any (read once)
  let showSubtitles = false;
  try { showSubtitles = localStorage.getItem('sr.subtitles') !== '0'; } catch { /* a convenience */ }
  function render() {
    const doc = state.doc;
    const versions = [...doc.deliverables].reverse();
    if (state.compareLatest) {  // the next step asked for it: the new version against the one before
      state.compareLatest = false;
      if (versions.length > 1) return compare(versions[0].id, versions[1].id);
    }
    const current = versions.find(item => item.id === selected) || versions[0];
    const other = compareWith && compareWith !== current?.id ? versions.find(item => item.id === compareWith) : null;
    const included = doc.shots.filter(shot => shot.included);
    const shot = included.filter(item => item.takes.length).length;
    const approved = included.filter(item => item.status === 'approved').length;
    const review = included.filter(item => item.status === 'rendered').length;
    const drafts = included.filter(item => actions.take(item)?.tier === 'draft').length;
    const latest = versions[0];
    const stale = latest && latest.edit_key && latest.edit_key !== doc.edit_key;  // the edit changed since the last export
    const method = item => ({ 'stream copy': 'joined without re-encoding', 'single encode': 'encoded once' }[item.method] || item.method || '');
    const name = item => item.path.split('/').pop();
    container.innerHTML = `<div class="deliver">
      <div class="deliver-hero">
        <div class="col" style="gap:10px"><div class="player" id="d-player" style="--aspect:${doc.brief.aspect.replace(':', '/')}">${other ? compareHtml(current, other)
          : current ? `<video id="d-video" data-path="${esc(current.path)}" src="${actions.file(current.path)}" controls playsinline poster="${current.poster ? actions.file(current.poster) : ''}">${subtitleTrack(current.path)}</video>${subtitleSwitch(current.path)}`
          : `<div class="empty"><div class="col" style="align-items:center">${icon('film')}<b>No version yet</b><span>Assemble the edit to watch it here.</span></div></div>`}</div>
          ${current === latest && !other && current ? `<div class="row fix-row"><button class="btn" id="fix-here" ${availability(actions.directorBlocked(), 'Pauses the video on the shot playing: say what should change, the showrunner fixes that and keeps the rest')}>${icon('director')} Something's wrong here</button><span class="muted">Pause on it and say what should change: the rest stays as it is.</span></div>` : ''}
          ${other ? `<div class="panel" style="padding:14px 16px"><div class="label">${icon('compare')} From version ${Math.min(number(current.id), number(other.id))} to version ${Math.max(number(current.id), number(other.id))}</div>
            ${changes ? (changes.length ? `<ul class="changes">${changes.map(line => `<li>${esc(line)}</li>`).join('')}</ul>` : '<div class="muted">No change in the edit.</div>') : '<div class="muted">Reading both versions…</div>'}
            <div class="row fix-row" style="margin-top:10px"><button class="btn small" id="keep-older">${icon('undo')} Go back to version ${Math.min(number(current.id), number(other.id))}</button><span class="muted">One change you can undo; the newer version stays in the list.</span></div></div>` : ''}</div>
        <div class="col" style="gap:14px">
          ${stale ? `<div class="stale-note">${icon('alert')}<span><b>The edit changed since the last version.</b> Assemble again to include your latest changes.</span></div>` : ''}
          <div class="panel" style="padding:16px"><div class="label">${icon('target')} Before the final cut</div><div class="checklist">
            ${check(shot === included.length && included.length, `${shot}/${included.length} shots shot`)}${doc.brief.review_before_edit ? check(approved === included.length && included.length, `${approved}/${included.length} approved by you`, review ? `${review} waiting for your review` : '') : ''}
            ${doc.brief.draft_resolution ? check(!drafts, drafts ? `${drafts}/${included.length} shots are still draft` : 'No shot is a draft', drafts ? 'The edit is made at the largest size among its takes: Shoot Final on the Board renders them at the target' : '') : ''}
            ${check(doc.brief.song || doc.edit.audio_mode === 'clips', doc.edit.audio_mode === 'song' ? 'Soundtrack: the song' : doc.edit.audio_mode === 'mix' ? 'Soundtrack: song and shot sound' : 'Soundtrack: shot sound')}</div>
            <div class="row" style="margin-top:12px" title="The shape of the export, cropped from the middle of the picture: nothing is shot again"><span class="muted grow" style="font-size:12.5px">${icon('ratio')} Frame</span>
              <select class="select" id="frame" style="width:auto">${[['', 'As shot'], ['2.39:1', '2.39:1 cinema'], ['2:1', '2:1'], ['1.85:1', '1.85:1'], ['16:9', '16:9'], ['4:3', '4:3'], ['1:1', '1:1 square'], ['4:5', '4:5 portrait'], ['9:16', '9:16 vertical']].map(([value, label]) => `<option value="${value}" ${(doc.edit.frame || '') === value ? 'selected' : ''}>${label}</option>`).join('')}</select></div>
            <div class="row" style="margin-top:12px"><button class="btn ${latest && !stale ? '' : 'primary'} grow" id="assemble" ${availability(actions.assembleBlocked(doc))}>${icon('film')} ${latest ? 'Assemble again' : 'Assemble'}</button>
              <button class="btn" id="ask" ${availability(actions.directorBlocked() || actions.assembleBlocked(doc), 'The showrunner assembles the edit, watches it and reports')}>${icon('director')} Showrunner review</button></div></div>
          ${current ? `<div class="panel" style="padding:16px"><div class="label">${icon('info')} Version ${number(current.id)} · ${esc(clock(current.time))}</div><div class="col" style="gap:6px;font-size:13px">
            <div class="row"><span class="muted grow">Length</span><b>${formatDuration(current.duration_s)}</b></div>
            <div class="row"><span class="muted grow">Picture</span><b>${current.width || '?'}×${current.height || '?'}${current.fps ? ` · ${current.fps} fps` : ''}</b></div>
            <div class="row"><span class="muted grow">Made by</span><b>${current.by === 'deepy' ? 'the showrunner' : 'you'} · ${esc(method(current))}</b></div>
            <div class="row"><span class="muted grow">When</span><b>${ago(current.time)}</b></div></div>
            ${state.upscaling ? `<div class="muted" role="status" style="margin-top:12px">${esc(state.upscaling.status || 'Upscaling…')}${state.upscaling.step != null && state.upscaling.steps > 0 ? ` · ${esc(state.upscaling.step)}/${esc(state.upscaling.steps)}` : ''}</div>`
              : `<div class="col" style="gap:6px;margin-top:12px"><div class="row" style="gap:6px;flex-wrap:nowrap"><select class="select grow" id="upscale" title="The same edit at a larger size, by one of WanGP's upsamplers: faces and lips stay as they are. For more detail in every shot, Shoot Final renders them again at the target size"><option value="">Upscale this version…</option></select>
                <select class="select" id="upscale-scale" hidden title="How many times larger" style="width:auto"></select><button class="btn" id="upscale-go" hidden>${icon('bolt')} Upscale</button></div>
                <div class="muted" id="upscale-help" hidden style="font-size:12.5px"></div></div>`}
            <select class="select" id="other-format" style="margin-top:12px" title="Makes the shots again in another format; this version stays as it is" ${actions.directorBlocked() ? 'disabled' : ''}><option value="">Make it in another format…</option>${['16:9', '9:16', '1:1', '4:3', '2.39:1'].filter(aspect => aspect !== doc.brief.aspect).map(aspect => `<option value="${aspect}">${aspect}${aspect === '9:16' ? ' (vertical)' : aspect === '1:1' ? ' (square)' : ''}</option>`).join('')}</select>
            <a class="btn ${stale ? '' : 'primary'}" style="margin-top:12px;width:100%" href="${actions.file(current.path, true)}" download="${esc(name(current))}">${icon('download')} Download${current === latest && stale ? ' (previous edit)' : ''}</a></div>` : ''}
        </div></div>
      ${current === latest && !other ? reviewPanel(latest, actions.directorBlocked()) : ''}
      ${soundPanel(doc)}
      ${versions.length ? `<div class="panel"><div class="panel-head"><h3>Versions</h3><span class="hint">click to watch · compare two · open one to bring back what it used</span></div><div class="versions">${versions.map(item => `<div class="version ${item.id === current?.id ? 'on' : ''} ${item.id === other?.id ? 'cmp' : ''}" data-version="${item.id}">
          ${item.poster ? `<img src="${actions.file(item.poster)}" alt="">` : ''}<div class="grow"><b>Version ${number(item.id)}</b> <span class="muted">· ${esc(clock(item.time))}</span><div class="muted" style="font-size:12px">${formatDuration(item.duration_s)} · ${item.width || '?'}×${item.height || '?'} · ${esc(method(item))}</div></div><span class="muted" style="font-size:12px">${ago(item.time)}</span>
          ${item.id !== current?.id ? `<button class="btn small ghost" data-compare="${item.id}" title="Watch it side by side with the version above, and see what changed">${icon('compare')} Compare</button>` : ''}
          <button class="btn small ghost" data-open="${item.id}" title="See what this version used and bring pieces of it back">${icon('layers')} Open</button></div>`).join('')}</div></div>` : ''}
    </div>`;
    container.querySelector('#assemble').onclick = async event => {
      const button = event.currentTarget;
      button.disabled = true;
      button.innerHTML = '<span class="spinner"></span> Assembling…';
      if (await actions.assemble()) selected = null;
      render();
    };
    container.querySelector('#ask').onclick = () => actions.direct('assemble');
    container.querySelector('#frame').onchange = event => actions.ops([{ op: 'edit', fields: { frame: event.target.value } }]);
    container.querySelector('#deep-review')?.addEventListener('click', () => actions.direct('review', '', [], { show: true }));
    container.querySelector('#review-fix-all')?.addEventListener('click', () => {
      const found = latest.review.findings.filter(item => item.shots.length);
      askForFix([...new Set(found.flatMap(item => item.shots))], null, undefined, found.map(item => `${item.at_s == null ? '' : `${formatTime(item.at_s)}: `}${item.text}`).join('\n'));
    });
    container.querySelectorAll('[data-review-at]').forEach(button => button.onclick = () => {
      const video = container.querySelector('#d-video');
      if (video) { video.currentTime = +button.dataset.reviewAt; video.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }
    });
    container.querySelectorAll('[data-review-fix]').forEach(button => button.onclick = () => {
      const item = latest.review.findings[+button.dataset.reviewFix];
      askForFix(item.shots, item.at_s, undefined, item.text);
    });
    container.querySelector('#fix-here')?.addEventListener('click', () => {
      const video = container.querySelector('#d-video');
      video.pause();
      if (video.currentTime > 0) askForFix([shotAt(doc, video.currentTime)].filter(Boolean), video.currentTime);
      else askForFix([]);
    });
    container.querySelector('#other-format')?.addEventListener('change', event => { const aspect = event.target.value; event.target.value = ''; if (aspect) actions.makeFormat(aspect); });
    const upscale = container.querySelector('#upscale');
    if (upscale && !state.upscaling) {
      upscalers ??= api.upscalers().then(result => result.upscalers).catch(() => []);
      const scale = container.querySelector('#upscale-scale'), go = container.querySelector('#upscale-go'), help = container.querySelector('#upscale-help');
      let list = [];
      upscalers.then(found => {  // the upsamplers enabled in WanGP, named as there
        if (!container.contains(upscale)) return;
        list = found;
        upscale.insertAdjacentHTML('beforeend', list.length ? list.map(item => `<option value="${esc(item.id)}" title="${esc(item.description || '')}">${esc(item.label)}</option>`).join('') : '<option disabled>No upsampler is enabled in Configuration > Extensions</option>');
      });
      upscale.addEventListener('change', () => {  // its scales, if it offers several, and what it does
        const item = list.find(entry => entry.id === upscale.value);
        scale.innerHTML = (item?.multipliers || []).map(value => `<option value="${value}">×${value}</option>`).join('');
        scale.hidden = !item?.multipliers.length;
        go.hidden = !item;
        Object.assign(help, { hidden: !item?.description, textContent: item?.description || '' });
      });
      go.addEventListener('click', async () => {
        const item = list.find(entry => entry.id === upscale.value);
        if (!item) return;
        const multiplier = item.multipliers.length ? +scale.value : null;
        state.upscaling = { version: current.id };
        render();
        try {
          await api.upscale(state.pid, current.id, item.id, multiplier);
          if (state.upscaling) toast('The upscaled video will appear in Versions.', 'info');
        } catch (error) {
          state.upscaling = null;
          render();
          toast(error.message, 'error', 7000);
        }
      });
    }
    bindSound();
    container.querySelectorAll('[data-version]').forEach(element => element.onclick = () => { selected = element.dataset.version; compareWith = null; render(); });
    container.querySelectorAll('[data-compare]').forEach(button => button.onclick = event => { event.stopPropagation(); compare(current.id, button.dataset.compare); });
    container.querySelector('#keep-older')?.addEventListener('click', async () => {
      const older = number(current.id) < number(other.id) ? current : other;
      try { await api.restoreVersion(state.pid, older.id); toast(`Version ${number(older.id)} restored. Undo: Ctrl+Z`, 'ok', 6000); } catch (error) { toast(error.message, 'error', 7000); }
    });
    container.querySelectorAll('[data-open]').forEach(button => button.onclick = event => { event.stopPropagation(); openVersion(button.dataset.open); });
    if (other) bindCompare();
    else if (current) subtitles.has(current.path) ? bindSubtitles() : readSubtitles(current.path);
  }

  async function compare(id, against) {
    selected = id;
    compareWith = against;
    changes = null;
    render();
    container.querySelector('#d-player').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    try { changes = (await api.version(state.pid, against, id)).changes; } catch (error) { changes = [error.message]; }
    render();
  }

  // The subtitles a version carries, over the player on request: the export keeps them as a track the viewer turns on.
  const subtitleTrack = path => subtitles.get(path) ? `<track kind="subtitles" label="Subtitles" srclang="${esc(state.doc.brief.language || 'en')}" src="${subtitles.get(path)}">` : '';
  const subtitleSwitch = path => subtitles.get(path) ? `<button class="btn small player-subtitles" id="d-subtitles" role="switch" aria-checked="false" title="Show or hide the subtitles this version carries">${icon('captions')}<span>Subtitles: off</span></button>` : '';
  async function readSubtitles(path) {
    subtitles.set(path, '');
    try {
      const { vtt } = await api.subtitles(state.pid, path);
      if (vtt.includes('-->')) subtitles.set(path, URL.createObjectURL(new Blob([vtt], { type: 'text/vtt' })));
    } catch { return; }  // the player plays without them
    const video = container.querySelector('#d-video');
    if (!subtitles.get(path) || video?.dataset.path !== path) return;
    video.insertAdjacentHTML('beforeend', subtitleTrack(path));  // added in place: a version already playing goes on
    video.insertAdjacentHTML('afterend', subtitleSwitch(path));
    bindSubtitles();
  }
  function bindSubtitles() {
    const video = container.querySelector('#d-video'), button = container.querySelector('#d-subtitles'), track = video?.textTracks[0];
    if (!track || !button) return;
    const paint = () => {
      const on = track.mode === 'showing';
      button.classList.toggle('active', on);
      button.setAttribute('aria-checked', String(on));
      button.lastElementChild.textContent = `Subtitles: ${on ? 'on' : 'off'}`;
    };
    button.onclick = () => {
      showSubtitles = track.mode !== 'showing';
      try { localStorage.setItem('sr.subtitles', showSubtitles ? '1' : '0'); } catch { /* a convenience */ }
      track.mode = showSubtitles ? 'showing' : 'hidden';
      paint();
    };
    video.textTracks.onchange = () => { showSubtitles = track.mode === 'showing'; paint(); };  // the player's own captions menu switches them too
    track.mode = showSubtitles ? 'showing' : 'hidden';
    paint();
  }

  // Two versions in one frame, a handle to slide between them, played in sync (as takes are compared in the shot panel).
  function compareHtml(a, b) {
    const poster = item => item.poster ? ` poster="${actions.file(item.poster)}"` : '';
    return `<video id="cmp-a" src="${actions.file(a.path)}"${poster(a)} preload="auto" playsinline muted></video>
      <div class="compare" id="cmp-clip" style="clip-path:inset(0 0 0 50%)"><video id="cmp-b" src="${actions.file(b.path)}"${poster(b)} preload="auto" playsinline muted></video></div>
      <div class="compare-handle" id="cmp-handle" style="left:50%"></div>
      <span class="tag compare-label" style="left:8px">A · version ${number(a.id)}</span><span class="tag compare-label" style="right:8px;left:auto;background:rgba(56,225,208,.85);color:#002b28">B · version ${number(b.id)}</span>
      ${COMPARE_SEEK}
      <div class="row" style="position:absolute;bottom:8px;left:50%;transform:translateX(-50%);z-index:4;flex-wrap:nowrap"><button class="btn small" id="cmp-play">${icon('play')} Play both</button>
        <button class="btn small" id="cmp-sound" title="Hear the other version">${icon('audio')} Sound: A</button><button class="btn small" id="cmp-done">${icon('x')} Done</button></div>`;
  }
  function bindCompare() {
    const player = container.querySelector('#d-player'), handle = container.querySelector('#cmp-handle'), clip = container.querySelector('#cmp-clip');
    const a = container.querySelector('#cmp-a'), b = container.querySelector('#cmp-b');
    a.muted = false;
    handle.addEventListener('pointerdown', event => {
      handle.setPointerCapture(event.pointerId);
      handle.onpointermove = move => {
        const rect = player.getBoundingClientRect(), ratio = Math.max(0, Math.min(1, (move.clientX - rect.left) / rect.width));
        handle.style.left = `${ratio * 100}%`;
        clip.style.clipPath = `inset(0 0 0 ${ratio * 100}%)`;
      };
    });
    handle.addEventListener('pointerup', () => { handle.onpointermove = null; });
    container.querySelector('#cmp-play').onclick = event => {
      if (a.paused) { b.currentTime = a.currentTime; a.play(); b.play(); event.currentTarget.innerHTML = `${icon('pause')} Pause`; }
      else { a.pause(); b.pause(); event.currentTarget.innerHTML = `${icon('play')} Play both`; }
    };
    container.querySelector('#cmp-sound').onclick = event => { a.muted = !a.muted; b.muted = !a.muted; event.currentTarget.innerHTML = `${icon('audio')} Sound: ${a.muted ? 'B' : 'A'}`; };
    container.querySelector('#cmp-done').onclick = () => { compareWith = null; render(); };
    const jump = bindCompareSeek(container);
    // A change names its shot by its place in the later cut: a click goes there, when that cut is the current one.
    const places = segments(state.doc, actions.take), newest = state.doc.deliverables.at(-1)?.id;
    if (newest === selected || newest === compareWith) container.querySelectorAll('.changes li').forEach(item => {
      const place = places[+(/^Shot (\d+)/.exec(item.textContent)?.[1] || 0) - 1];
      if (place) { item.classList.add('jump'); item.title = 'Go to this shot'; item.onclick = () => jump(place.start + 0.05); }
    });
  }

  // A version opened: what it used (shots and their takes, cast, text, sound), each piece one click from coming back, and the whole
  // version to restore or to start a new production from.
  async function openVersion(id) {
    let data;
    try { data = await api.version(state.pid, id); } catch (error) { toast(error.message, 'error', 8000); return; }
    const back = h('<div class="modal-back"><div class="modal version-view" role="dialog" aria-modal="true"></div></div>');
    const modal = back.querySelector('.modal');
    const keys = event => { if (event.key === 'Escape' && !document.querySelector('.modal-back ~ .modal-back')) { event.stopPropagation(); close(); } };  // a confirm on top closes first
    const close = () => { back.remove(); document.removeEventListener('keydown', keys); };
    back.addEventListener('click', event => { if (event.target === back) close(); });
    document.addEventListener('keydown', keys);
    document.getElementById('overlay-root').append(back);
    let now = state.doc;
    const paint = () => { modal.innerHTML = versionHtml(number(id), data, now); bind(); };
    const bind = () => {
      modal.querySelector('[data-close]').onclick = close;
      modal.querySelectorAll('[data-bring]').forEach(button => button.onclick = async () => {
        button.disabled = true;
        try {
          await api.bringBack(state.pid, id, button.dataset.bring, button.dataset.item);
          [now, data] = await Promise.all([api.get(state.pid), api.version(state.pid, id)]);
          toast('Brought back. Undo: Ctrl+Z', 'ok');
          paint();
        } catch (error) { toast(error.message, 'error', 7000); button.disabled = false; }
      });
      modal.querySelector('[data-restore]').onclick = async () => {
        if (!(await confirmDialog({ title: `Restore version ${number(id)}?`, text: 'The production goes back to what this version used: shots, takes, cast, text and sound. Nothing is deleted: takes made since stay on their shots and shots added since stay, out of the edit. Undo brings today\'s state back.', ok: 'Restore' }))) return;
        try { await api.restoreVersion(state.pid, id); toast(`Version ${number(id)} restored. Undo: Ctrl+Z`, 'ok', 6000); close(); } catch (error) { toast(error.message, 'error', 7000); }
      };
      modal.querySelector('[data-branch]').onclick = async () => {
        try { const copy = await api.duplicateVersion(state.pid, id); toast(`"${copy.title}" created`, 'ok', 6000); close(); location.hash = `#/p/${copy.id}/storyboard`; } catch (error) { toast(error.message, 'error', 7000); }
      };
    };
    paint();
  }

  // Sound and subtitles: the sound in one line (placed on the Timeline, where it plays against the picture), and the subtitle files.
  function bindSound() {
    const edit = () => state.doc.edit;
    container.querySelector('#edit-sound').onclick = () => actions.go('timeline');
    container.querySelector('#song-subtitles')?.addEventListener('click', () => actions.ops([{ op: 'edit', fields: { song_subtitles: !edit().song_subtitles } }]));
    container.querySelectorAll('[data-subtitle]').forEach(button => button.onclick = () => actions.ops([{ op: 'edit', fields: { subtitles: edit().subtitles.filter((_, number) => number !== +button.dataset.subtitle) } }]));
    container.querySelector('#add-srt')?.addEventListener('click', async () => {
      const files = await pickFiles('.srt', false);
      if (files.length) try { await api.upload(state.pid, files[0], 'subtitles'); toast('Subtitles added.', 'ok'); } catch (error) { toast(error.message, 'error'); }
    });
  }

  render();
  return { update() { markSeen(); render(); }, assembling: render, upscaling: render, destroy() { subtitles.forEach(url => url && URL.revokeObjectURL(url)); } };
}

// When a version was made: the time, with the day when it was not today.
function clock(timestamp) {
  const date = new Date(timestamp * 1000), today = date.toDateString() === new Date().toDateString();
  return (today ? 'made at ' : 'made ') + date.toLocaleString(undefined, today ? { hour: '2-digit', minute: '2-digit' } : { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

// What a version used, beside today's production: a piece already in use is marked, the others get a "Bring back".
function versionHtml(number, data, now) {
  const doc = data.doc, version = data.deliverable;
  const used = shot => shot.takes.find(take => take.id === shot.chosen_take) || null;
  const today = id => now.shots.find(shot => shot.id === id);
  const shots = doc.shots.filter(shot => shot.included).map((shot, index) => {
    const take = used(shot), current = today(shot.id);
    const state_ = !current ? ['shot', 'Bring back the shot'] : !take ? null : used(current)?.path === take.path ? null : ['take', 'Use this take again'];
    return `<div class="vshot">${take?.poster ? `<img src="${actions.file(take.poster)}" alt="">` : '<div class="vshot-empty"></div>'}
      <div class="col" style="gap:2px;min-width:0"><b>${index + 1}. ${esc(shot.title || 'Untitled')}</b><span class="muted" style="font-size:11.5px">${take ? `take ${take.id.slice(1)}` : 'no take'}${current ? '' : ' · removed since'}</span>
      ${state_ ? `<button class="btn small" data-bring="${state_[0]}" data-item="${shot.id}">${icon('undo')} ${state_[1]}</button>` : '<span class="tag" style="align-self:flex-start">In the edit</span>'}</div></div>`;
  }).join('');
  const sameMember = (old, member) => member && ['name', 'master', 'voice'].every(key => (old[key] || null) === (member[key] || null)) && JSON.stringify(old.looks || []) === JSON.stringify(member.looks || []);
  const cast = doc.cast.map(member => `<div class="vcast">${member.master ? `<img src="${actions.file(member.master)}" alt="">` : '<div class="vshot-empty"></div>'}
    <div class="col" style="gap:4px;min-width:0"><b>${esc(member.name || member.id)}</b>${member.voice ? `<audio controls preload="none" src="${actions.file(member.voice)}"></audio>` : ''}
    ${sameMember(member, now.cast.find(item => item.id === member.id)) ? '<span class="tag" style="align-self:flex-start">As today</span>' : `<button class="btn small" data-bring="cast" data-item="${member.id}">${icon('undo')} Bring back as in this version</button>`}</div></div>`).join('');
  const texts = doc.edit.overlays.map(item => `<div class="vrow"><span class="chip">${esc(item.style || 'picture')}</span><span class="grow">${esc(item.text || item.path.split('/').pop())}</span>
    ${now.edit.overlays.some(other => other.path === item.path) ? '<span class="tag">In the edit</span>' : `<button class="btn small" data-bring="overlay" data-item="${item.id}">${icon('undo')} Bring back</button>`}</div>`).join('');
  const tracks = doc.edit.audio_tracks.map((item, index) => `<div class="vrow"><span class="grow">${esc(item.path.split('/').pop())}</span><audio controls preload="none" src="${actions.file(item.path)}"></audio>
    ${now.edit.audio_tracks.some(other => other.path === item.path) ? '<span class="tag">In the edit</span>' : `<button class="btn small" data-bring="track" data-item="${index}">${icon('undo')} Bring back</button>`}</div>`).join('');
  const subtitles = doc.edit.subtitles.map((item, index) => `<div class="vrow"><span class="grow">${esc(item.path.split('/').pop())}</span>
    ${now.edit.subtitles.some(other => other.path === item.path) ? '<span class="tag">In the edit</span>' : `<button class="btn small" data-bring="subtitle" data-item="${index}">${icon('undo')} Bring back</button>`}</div>`).join('');
  return `<div class="row"><h3 class="grow">Version ${number} <span class="muted" style="font-weight:500;font-size:13px">${esc(clock(version.time))} · ${formatDuration(version.duration_s)}</span></h3>
      <button class="btn small ghost icon" data-close title="Close">${icon('x')}</button></div>
    <div class="version-body">
      <div><div class="label">${icon('compare')} Changed since</div>${data.changes.length ? `<ul class="changes">${data.changes.map(line => `<li>${esc(line)}</li>`).join('')}</ul>` : '<div class="muted">Nothing: today\'s edit is this version.</div>'}</div>
      <div><div class="label">${icon('film')} Shots</div><div class="vshots">${shots || '<div class="muted">No shot.</div>'}</div></div>
      ${cast ? `<div><div class="label">${icon('users')} Cast</div><div class="vshots">${cast}</div></div>` : ''}
      ${texts ? `<div><div class="label">${icon('note')} Text</div>${texts}</div>` : ''}
      ${tracks ? `<div><div class="label">${icon('audio')} Sound tracks</div>${tracks}</div>` : ''}
      ${subtitles ? `<div><div class="label">${icon('note')} Subtitle files</div>${subtitles}</div>` : ''}
    </div>
    <div class="actions"><button class="btn" data-branch title="A new production starting from this version; this one stays as it is">${icon('layers')} Duplicate from this version</button>
      <button class="btn primary" data-restore title="Go back to this version, as one change you can undo">${icon('undo')} Restore this version</button></div>`;
}

// Deep Review: a version measured against its script, on request. A fault is measured, a check is for the user's eyes.
function reviewPanel(version, blocked) {
  if (!version) return '';
  const findings = version.review?.findings || [], faults = findings.filter(item => item.level === 'fault').length;
  const summary = !version.review ? 'Measures this version against its script: words, subtitles, voices, lips, sound and picture, then looks at every shot. It takes some minutes and changes nothing.'
    : findings.length ? `${count(faults, 'fault')} measured, ${count(findings.length - faults, 'thing')} to check by eye.` : 'Nothing found.';
  const row = (item, index) => `<div class="review-row ${item.level}"><span class="tag">${item.level === 'fault' ? 'Fault' : 'Check'}</span>
    ${item.at_s == null ? '<span class="review-at"></span>' : `<button class="btn small ghost review-at mono" data-review-at="${item.at_s}" title="Go to this moment">${formatTime(item.at_s)}</button>`}
    <span class="grow">${esc(item.text)}</span><button class="btn small" data-review-fix="${index}" ${availability(blocked, 'Opens the fix window with this shot and this note')}>Fix…</button></div>`;
  return `<div class="panel"><div class="panel-head"><h3>Deep Review</h3><span class="hint">${esc(summary)}</span><span class="grow"></span>
      <button class="btn small" id="deep-review" ${availability(blocked, 'Takes some minutes and changes nothing')}>${icon('target')} ${version.review ? 'Review again' : 'Deep Review'}</button>
      ${findings.some(item => item.shots.length) ? `<button class="btn small" id="review-fix-all" ${availability(blocked, 'Opens the fix window with these shots and these notes, to edit before you send them')}>${icon('director')} Fix these…</button>` : ''}</div>
    ${findings.length ? `<div class="review-list">${findings.map(row).join('')}</div>` : ''}</div>`;
}

function soundPanel(doc) {
  const edit = doc.edit, name = path => path.split('/').pop().replace(/-[0-9a-f]{6}(\.\w+)$/, '$1');
  const lines = doc.shots.filter(shot => shot.included && shot.takes.length).reduce((count, shot) => count + (shot.dialogue || []).filter(line => (line.line || '').trim()).length, 0);  // what assemble subtitles
  const soundtrack = { song: 'Song only', clips: 'Shot sound only', mix: 'Song and shot sound' }[doc.brief.song ? edit.audio_mode : 'clips'];
  const tracks = edit.audio_tracks.length ? count(edit.audio_tracks.length, 'track') + ' over the edit' : 'no track over the edit';
  const song = doc.brief.song && edit.audio_mode === 'song';  // its lines are the song's lyrics: a subtitle track of them only when asked
  return `<div class="panel"><div class="panel-head"><h3>Sound and subtitles</h3><span class="hint">What the export plays and shows, besides the picture</span></div>
    <div class="col" style="gap:14px">
      <div class="row" style="flex-wrap:wrap"><span class="label" style="margin:0">${icon('music')} Sound</span><span>${soundtrack}${edit.level_voices && doc.brief.voices_from_model && edit.audio_mode !== 'song' ? ', voices evened out' : ''} · ${tracks}</span><span class="grow"></span>
        <button class="btn small" id="edit-sound" title="The soundtrack and the tracks (narration, score, effects) are placed on the Timeline">${icon('timeline')} Edit on the Timeline</button></div>
      <div><div class="label">${icon('note')} Subtitles <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:500">a track the viewer turns on, never burnt into the picture</span></div>
        ${edit.subtitles.length ? edit.subtitles.map((item, index) => `<div class="row" style="font-size:13px"><b>${esc(name(item.path))}</b><span class="chip">${esc(item.language || 'eng')}</span><span class="grow"></span>
          <a class="btn small ghost" href="${actions.file(item.path, true)}" download="${esc(name(item.path))}">${icon('download')}</a><button class="btn small ghost icon" data-subtitle="${index}" title="Remove">${icon('x')}</button></div>`).join('')
          : song ? `<label class="row muted" style="font-size:12.5px;cursor:pointer;gap:10px" title="The words sung, timed on the song, as a track the viewer can turn on"><span class="toggle ${edit.song_subtitles ? 'on' : ''}" id="song-subtitles"></span>Lyrics as subtitles${edit.song_subtitles ? '' : ': none in the export'}</label>`
          : `<div class="muted" style="font-size:12.5px">${lines ? `From the shots' dialogue: ${lines} line${lines > 1 ? 's' : ''}, timed on the cut and written as in the script. An SRT file you add replaces them.` : 'None: the words written in the shots\' dialogue become subtitles, or add an SRT file.'}</div>`}
        <button class="btn small" id="add-srt" style="margin-top:8px">${icon('plus')} SRT file</button></div>
    </div></div>`;
}

function check(ok, text, extra = '') {
  return `<div class="check ${ok ? 'ok' : 'todo'}">${icon(ok ? 'check' : 'clock')}<span>${esc(text)}${extra ? ` <span class="muted">· ${esc(extra)}</span>` : ''}</span></div>`;
}
