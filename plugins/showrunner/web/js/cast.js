// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Cast: the people and recurring things of the production, with their reference pictures, master image and voice.
import { state, actions } from './app.js';
import { api } from './api.js';
import { icon, esc, art, h, fieldSaver, pickFiles, confirmDialog, promptDialog, toast, availability, AUDIO_ACCEPT, personFields, menu } from './ui.js';
import { BIN_TYPE } from './storyboard.js';
import { ideasFor, ideasHtml, bindIdeas, askForIdeas } from './ideas.js';
import { showItem } from './bin.js';

// The shots a cast member appears in that already have a take.
function shot_ids(member) { return state.doc.shots.filter(shot => shot.cast.includes(member.id) && shot.takes.length).map(shot => shot.id); }

// Cast members of the cast library or of the user's other productions, copied here with their pictures and voice: a member of the same name here is updated.
async function copyCast(closed) {
  let sources;
  try { sources = await api.castSources(state.pid); } catch (error) { toast(error.message, 'error'); return; }
  const shelf = sources.find(source => source.library), others = sources.filter(source => !source.library);
  const here = new Set(state.doc.cast.map(member => member.name.toLowerCase()).filter(Boolean));
  const person = (source, member) => `<label class="copy-member"><input type="checkbox" data-source="${source.id}" value="${member.id}">
      ${member.picture ? `<img src="${api.file(source.id, member.picture)}" alt="" loading="lazy">` : `<span class="ph" style="${art(member.id, member.name)}"></span>`}
      <span class="grow"><b>${esc(member.name || 'Unnamed')}</b><span class="muted">${esc([member.role, member.voice && 'voice', here.has(member.name.toLowerCase()) && `updates the ${member.name} here`].filter(Boolean).join(' · '))}</span></span>
      ${source.library ? `<button class="btn small ghost icon" data-unshelve="${member.id}" title="Remove ${esc(member.name || 'this member')} from the cast library (productions that copied them keep their copy)">${icon('x')}</button>` : ''}</label>`;
  const back = h(`<div class="modal-back"><div class="modal copy-cast" role="dialog" aria-modal="true"><h3>${icon('book')} Cast library</h3>
    <p>Tick the members to add to this production, with their pictures, looks, voice and LoRA. The library and your other productions do not change.</p>
    <div class="copy-list"><div class="copy-source shelf"><div class="copy-title">In your library${shelf ? ` · ${shelf.cast.length}` : ''}</div>
        ${shelf ? `<div class="shelf-grid">${shelf.cast.map(member => person(shelf, member)).join('')}</div>` : `<div class="muted">Empty so far. The ${icon('book')} button on a cast card saves that member here, for all your productions.</div>`}</div>
      ${others.map(source => `<div class="copy-source"><div class="copy-title">From ${esc(source.title)}</div>${source.cast.map(member => person(source, member)).join('')}</div>`).join('')}</div>
    <div class="actions"><button class="btn ghost" data-r="0">Close</button><button class="btn primary" data-r="1" disabled style="min-width:96px">Add</button></div></div></div>`);
  const ok = back.querySelector('[data-r="1"]'), checked = () => [...back.querySelectorAll('input:checked')];
  const close = () => { back.remove(); document.removeEventListener('keydown', keys); closed?.(); };
  const keys = event => { if (event.key === 'Escape') { event.stopPropagation(); close(); } };
  back.addEventListener('change', () => {  // one production at a time: its members are copied together
    const source = checked()[0]?.dataset.source;
    back.querySelectorAll('input').forEach(input => { input.disabled = !!source && input.dataset.source !== source; });
    ok.disabled = !source;
    ok.textContent = source ? `Add ${checked().length}` : 'Add';
  });
  back.addEventListener('click', async event => {
    const unshelve = event.target.closest('[data-unshelve]');
    if (unshelve) {
      event.preventDefault();
      try { await api.removeFromLibrary(unshelve.dataset.unshelve); unshelve.closest('.copy-member').remove(); back.dispatchEvent(new Event('change')); toast('Removed from the cast library.'); } catch (error) { toast(error.message, 'error'); }
      return;
    }
    if (event.target === back || event.target.closest('[data-r="0"]')) close();
    else if (event.target.closest('[data-r="1"]')) {
      const picked = checked();
      ok.disabled = true;
      try {
        await api.importCast(state.pid, picked[0].dataset.source, picked.map(input => input.value));
        close();
        toast(`Added ${picked.length === 1 ? 'one member' : `${picked.length} members`} to the cast.`, 'ok');
      } catch (error) { ok.disabled = false; toast(error.message, 'error', 7000); }
    }
  });
  document.addEventListener('keydown', keys);
  document.getElementById('overlay-root').append(back);
}

// A whole cast as a .zip, to keep, to share or to open in another WanGP; and back.
function download(url) { Object.assign(document.createElement('a'), { href: url, download: '' }).click(); }
async function importCast(target, done) {
  const files = await pickFiles('.zip', false);
  if (!files.length) return;
  try {
    const { cast } = await api.importCastFile(target, files[0]);
    done?.();
    toast(`${cast.length === 1 ? 'One member' : `${cast.length} members`} imported into ${target === 'library' ? 'the cast library' : 'the cast'}.`, 'ok');
  } catch (error) { toast(error.message, 'error', 7000); }
}

function castWidth() { try { return +(localStorage.getItem('sr.cast') || 300); } catch { return 300; } }  // the cards' least width: the slider's, as on the Board

export function mountCast(container) {
  container.innerHTML = `<div class="toolbar cast-toolbar"><h2>Cast</h2><span class="stat lbl-2" id="cast-stat"></span><div class="grow"></div>
    <input type="range" class="range" id="cast-size" min="240" max="640" step="10" value="${castWidth()}" style="width:96px;flex:none" title="Card size">
    <button class="btn small" id="cast-ask">${icon('director')}<span class="lbl-1">Ask the showrunner for master images</span></button><button class="btn small" id="cast-copy" title="Your cast library: see who is in it, and add people, places or things from it or from your other productions">${icon('book')}<span class="lbl-3">Library</span></button><button class="btn small icon" id="cast-more" title="Export or import a cast">${icon('more')}</button><button class="btn small" id="cast-add-place" title="Add a place: a location that stays the same from shot to shot">${icon('plus')}<span class="lbl-2">Add a place</span></button><button class="btn primary small" id="cast-add" title="Add a person or a thing">${icon('plus')}<span class="lbl-3">Add</span></button></div><div class="cast-grid" id="cast"></div>`;
  const grid = container.querySelector('#cast');
  grid.style.setProperty('--cast-w', `${castWidth()}px`);
  container.querySelector('#cast-size').oninput = event => {
    grid.style.setProperty('--cast-w', `${event.target.value}px`);
    try { localStorage.setItem('sr.cast', event.target.value); } catch { /* a convenience */ }
  };
  const save = fieldSaver((id, fields) => actions.ops([{ op: 'update_cast', cast: id, fields }], { quiet: true }).catch(error => toast(error.message, 'error')), 450);
  let loras = null;  // the LoRA choices, once Settings has LoRAs on cast cards on
  let shelved = new Set();  // the names of the cast library's members: their cards say they are in it
  const loadShelf = () => api.library().then(found => { shelved = new Set(found.names.map(name => name.toLowerCase())); render(); }).catch(() => {});
  loadShelf();
  api.settings().then(settings => settings.cast_loras ? api.castLoras(state.pid) : null).then(found => { if (found) { loras = found; render(); } }).catch(error => toast(error.message, 'error', 6000));

  let buttons = [];  // the ones other plugins add to the cards: each opens a page of its plugin
  api.cardButtons().then(found => { if (found.length) { buttons = found; render(); } }).catch(() => {});
  function pluginRow(member, place) {
    const shown = buttons.filter(button => button.cards === 'all' || (button.cards === 'places') === place);
    const page = button => new URL(`..${button.url.replaceAll('{production}', encodeURIComponent(state.pid)).replaceAll('{card}', encodeURIComponent(member.id))}`, location.href).href;
    return shown.length ? `<div class="row plugin-buttons">${shown.map(button => `<a class="btn small" href="${esc(page(button))}" target="_blank" rel="noopener" title="${esc(button.title)}">${icon('expand')}<span>${esc(button.label)}</span></a>`).join('')}</div>` : '';
  }

  // A member's LoRA, among those of the model families this production uses; the shots of other families are made without it.
  function loraRow(member) {
    if (!loras) return '';
    const lora = member.lora, known = lora && loras.families.some(family => family.folder === lora.folder && family.loras.includes(lora.file));
    const name = file => file.split(/[\\/]/).pop().replace(/\.safetensors$/i, '');
    const shots = state.doc.shots.filter(shot => shot.cast.includes(member.id) && shot.included);
    const fitting = lora ? shots.filter(shot => loras.shots[shot.id] === lora.folder).length : 0;
    const value = item => esc(JSON.stringify([item.folder, item.file]));
    return `<div class="cast-lora"><div class="row"><span class="muted" style="font-size:12.5px">LoRA</span><select class="select grow" data-lora title="LoRA of this cast member"><option value="">No LoRA</option>
        ${lora && !known ? `<option value="${value(lora)}" selected>${esc(name(lora.file))} (not found for the models in use)</option>` : ''}
        ${loras.families.map(family => `<optgroup label="${esc(`For ${family.label}`)}">${family.loras.map(file => `<option value="${value({ folder: family.folder, file })}" ${lora?.folder === family.folder && lora.file === file ? 'selected' : ''}>${esc(name(file))}</option>`).join('')}</optgroup>`).join('')}</select></div>
      ${lora ? `<div class="row"><input class="input" data-lora-field="trigger" value="${esc(lora.trigger || '')}" placeholder="Trigger word" title="Added to the prompts of the shots that use it" style="flex:1;min-width:0"><input class="input" data-lora-field="multiplier" type="number" min="0" max="2" step="0.05" value="${lora.multiplier}" title="Strength" style="width:74px"></div>
        <span class="muted" style="font-size:12px">Used on ${fitting} of the ${shots.length} ${shots.length === 1 ? 'shot' : 'shots'} showing them${fitting < shots.length ? ': the others use another family of models' : ''}.</span>` : ''}</div>`;
  }

  container.querySelector('#cast-add').onclick = async () => {
    const name = await promptDialog({ title: 'Who or what is it?', placeholder: 'Mia, the lead singer', ok: 'Add' });
    if (name?.trim()) actions.ops([{ op: 'add_cast', fields: personFields(name) }]);
  };
  container.querySelector('#cast-add-place').onclick = async () => {
    const name = await promptDialog({ title: 'Which place?', text: 'Shots that list this place get its picture as a reference, so the set stays the same. Drop your own photo on its card, or ask the showrunner for a picture.', placeholder: 'The Kitchen Kings Live studio', ok: 'Add' });
    if (name?.trim()) actions.ops([{ op: 'add_cast', fields: { name: name.trim(), role: 'place', description: '' } }]);
  };
  container.querySelector('#cast-copy').onclick = () => copyCast(loadShelf);
  container.querySelector('#cast-more').onclick = event => menu(event.currentTarget, [
    { label: 'Export this cast (.zip)', icon: 'download', unavailable: state.doc.cast.length ? '' : 'Add a cast member first.', action: () => download(api.exportCastUrl(state.pid)) },
    { label: 'Import a cast (.zip)…', icon: 'upload', action: () => importCast(state.pid) },
    '-',
    { label: 'Save the whole cast to the library', icon: 'book', unavailable: state.doc.cast.length ? '' : 'Add a cast member first.', action: () => saveToLibrary(state.doc.cast) },
    { label: 'Export the cast library (.zip)', icon: 'download', action: () => download(api.exportCastUrl('library')) },
    { label: 'Import a cast into the library…', icon: 'upload', action: () => importCast('library', loadShelf) },
  ]);
  async function saveToLibrary(members) {
    try {
      await api.saveToLibrary(state.pid, members.map(member => member.id));
      toast(members.length === 1 ? `${members[0].name || 'This member'} is in your cast library: every production can copy them from it.` : `${members.length} members saved to your cast library.`, 'ok');
      loadShelf();
    } catch (error) { toast(error.message, 'error', 7000); }
  }
  container.querySelector('#cast-ask').onclick = () => actions.direct('message', 'Make a master image for every cast member that has none (front-facing, neutral background, consistent with the brief and style; for a place, a wide view of it as the viewer should see it, without the cast or words, with the crowd that belongs to it), and record each one with the cast action.');

  function render() {
    const doc = state.doc;
    container.querySelector('#cast-stat').textContent = `${doc.cast.length} ${doc.cast.length === 1 ? 'member' : 'members'} · used in ${doc.shots.filter(shot => shot.cast.length).length} shots`;
    const blocked = actions.directorBlocked(), ask = container.querySelector('#cast-ask');
    const reason = blocked || (!doc.cast.length ? 'Add a cast member first.' : doc.cast.every(member => member.master || member.images.length) ? 'Every cast member has a picture.' : '');
    ask.disabled = !!reason;
    ask.title = reason || 'Ask the showrunner for master images: a reference picture for each member that has none';
    grid.innerHTML = doc.cast.map(member => {
      const master = member.master || member.images[0], place = ['place', 'location', 'set'].includes((member.role || '').trim().toLowerCase());
      const uses = doc.shots.filter(shot => shot.cast.includes(member.id) || (shot.dialogue || []).some(line => line.speaker === member.id)).length;  // a narrator is in the shots it speaks in
      return `<article class="cast-card" data-cast="${member.id}">
        <div class="cast-hero">${master ? `<img src="${actions.file(master)}" alt="">` : `<div class="ph" style="${art(member.id, member.name)}"><div>${icon('image')}<div style="color:#fff;margin-top:6px">Drop a photo here</div></div></div>`}
          <button class="btn small icon lock ${member.locked ? 'active' : ''}" data-lock title="${member.locked ? 'Locked' : 'Lock: the showrunner keeps this look'}">${icon(member.locked ? 'lock' : 'unlock')}</button></div>
        <div class="cast-views">${member.images.map(path => `<span class="view"><img src="${actions.file(path)}" data-view="${esc(path)}" class="${path === member.master ? 'on' : ''}" title="${path === member.master ? 'The reference picture of every shot' : 'Click: make it the reference picture'}" alt=""><button class="x" data-drop-image="${esc(path)}" title="Remove this picture">${icon('x')}</button></span>`).join('')}
          <button class="btn small icon" data-add-image title="Add pictures" style="width:54px;height:54px;flex:none">${icon('plus')}</button></div>
        <div class="cast-body">
          <input class="input cast-name" data-field="name" value="${esc(member.name)}" placeholder="Name" title="Name: click to edit">
          <input class="input" data-field="role" value="${esc(member.role)}" placeholder="Role (lead singer, villain, the red car…)">
          <textarea class="textarea" data-field="description" rows="3" placeholder="${place ? 'What the place looks like, what must stay the same in every shot…' : 'Look, age, clothes, what must stay the same in every shot…'}">${esc(member.description)}</textarea>
          ${ideasFor('cast', member.id).length ? `<div class="ideas-on-card"><span class="muted" style="font-size:12px">The showrunner's ideas: nothing changes until you use one</span>${ideasHtml(ideasFor('cast', member.id), 'Their description becomes this idea, and its picture their reference picture (the pictures they have stay)')}</div>` : ''}
          ${member.looks?.length ? `<div class="looks">${member.looks.map(look => `<span class="look" title="${esc(look.description || look.name)}">${look.master ? `<img src="${actions.file(look.master)}" alt="">` : ''}<b>${esc(look.name || 'Look')}</b><span class="muted">${esc([...(look.sections || []), ...(look.shots || []).map(id => `shot ${state.doc.shots.findIndex(shot => shot.id === id) + 1}`)].join(', ') || 'no sequence')}</span></span>`).join('')}</div>` : ''}
          ${place ? '' : `<textarea class="textarea" data-field="voice_description" rows="2" placeholder="Voice: age, timbre, accent, pace (the showrunner makes the voice sample from it; every line is spoken in it)">${esc(member.voice_description || '')}</textarea>
          <div class="voice">${icon('audio')}${member.voice ? `<audio controls src="${actions.file(member.voice)}" style="height:30px;flex:1"></audio>` : `<span class="muted grow">No voice sample · drop audio here</span>`}<button class="btn small" data-add-voice>${member.voice ? 'Replace' : 'Add'}</button>${member.voice ? `<button class="btn small ghost icon" data-drop-voice title="Remove the voice sample (the showrunner makes a new one from the description)">${icon('x')}</button>` : ''}</div>
          ${loraRow(member)}`}
          ${pluginRow(member, place)}
          <div class="row"><span class="muted" style="font-size:12.5px">In ${uses} ${uses === 1 ? 'shot' : 'shots'}</span><span class="grow"></span>
            <button class="btn small" data-ideas ${availability(blocked, `Asks the showrunner for three other looks of ${place ? 'this place' : 'them'}, each with a picture. Nothing changes until you use one`)}>${icon('sparkles')}<span class="lbl-1">Ideas</span></button>
            <button class="btn small ${shelved.has((member.name || '').toLowerCase()) ? 'active' : ''}" data-shelve title="${shelved.has((member.name || '').toLowerCase()) ? 'In your cast library. Click to save the changes made here to it' : 'Save to your cast library: every production can then copy them, with their pictures, looks and voice'}">${icon('book')}<span class="lbl-2">${shelved.has((member.name || '').toLowerCase()) ? 'In library' : 'Save to library'}</span></button>
            <button class="btn small" data-new-picture ${availability(blocked, 'Asks the showrunner for a new reference picture from the description, after a recast or when the picture no longer matches it (a few minutes)')}>${icon('wand')}<span class="lbl-1">New picture</span></button>
            ${shot_ids(member).length ? `<button class="btn small" data-reshoot-cast ${availability(blocked, `Asks the showrunner to shoot again the ${shot_ids(member).length} shots showing them, with their look and voice as they are now`)}>${icon('play')}<span class="lbl-1">Re-shoot ${shot_ids(member).length}</span></button>` : ''}
            <button class="btn small ghost danger" data-remove>${icon('trash')}</button></div>
        </div></article>`;
    }).join('') + `<div class="add-shot" id="cast-drop" style="min-height:320px"><div class="col" style="align-items:center;text-align:center;padding:20px">${icon('users')}<b>Add a person or a thing</b><span class="muted">Drop photos here: each new photo becomes a cast member</span><button class="btn small" id="cast-from-library" title="Someone you already made: from your cast library or your other productions">${icon('book')}From the library…</button></div></div>`;
    bind();
  }

  function bind() {
    grid.querySelectorAll('[data-cast]').forEach(card => {
      const id = card.dataset.cast;
      const member = state.doc.cast.find(item => item.id === id);
      card.querySelectorAll('[data-field]').forEach(input => input.addEventListener('input', () => save(id, { [input.dataset.field]: input.value })));
      card.querySelector('[data-lock]').onclick = () => actions.ops([{ op: 'update_cast', cast: id, fields: { locked: !member.locked } }]);
      card.querySelector('[data-lora]')?.addEventListener('change', event => {
        const [folder, file] = event.target.value ? JSON.parse(event.target.value) : [];
        actions.ops([{ op: 'update_cast', cast: id, fields: { lora: file ? { file, folder, multiplier: member.lora?.multiplier ?? 1, trigger: member.lora?.trigger || '' } : null } }]);
      });
      card.querySelectorAll('[data-lora-field]').forEach(input => input.addEventListener('input', () => {
        const field = name => card.querySelector(`[data-lora-field="${name}"]`).value;
        save(id, { lora: { ...member.lora, trigger: field('trigger'), multiplier: +field('multiplier') || 0 } });
      }));
      card.querySelector('[data-reshoot-cast]')?.addEventListener('click', () => { save.flush(); actions.direct('reshoot', `${member.name || id} changed: shoot again the shots showing them, with their look and voice as they are now.`, shot_ids(member)); });
      card.querySelector('[data-shelve]').onclick = () => { save.flush(); saveToLibrary([member]); };
      card.querySelector('[data-ideas]').onclick = () => {
        save.flush();
        const place = ['place', 'location', 'set'].includes((member.role || '').trim().toLowerCase()), pictured = !!(member.master || member.images.length);
        const picture = place ? `with a wide view of it${pictured ? ', made from its current picture' : ''}`  // a place is its own setting
          : pictured ? 'with a picture made from their current one, front-facing, which keeps its background and light' : 'with a picture made from it, front-facing on a plain background';
        askForIdeas(member.name || 'this cast member', `Suggest three different looks for ${member.name || id} (${id}) without changing them: each a full description (look, age, clothes; for a place, what it looks like) in a sentence or two, written as their new description, ${picture}, in the production's style. Record each one with the idea action (cast_id ${id}, text, picture).`,
          { hint: place ? '' : pictured ? 'The background stays the same unless you ask for another.' : 'They come on a plain background unless you ask for another.' });
      };
      bindIdeas(card);
      card.querySelector('[data-new-picture]').onclick = () => { save.flush(); actions.direct('message', `Make a new reference picture of ${member.name || id} (${id}) from their description as it is now, make it their master, and tell me which shots should be shot again with it.`); };
      card.querySelector('.cast-hero img')?.addEventListener('click', () => showItem({ path: member.master || member.images[0], kind: 'image', name: member.name || 'Cast member' }));
      card.querySelectorAll('[data-view]').forEach(image => image.onclick = () => {  // a picture the showrunner made may be the reference without being among the views: it joins them
        const former = member.master && !member.images.includes(member.master) ? [member.master] : [];
        actions.ops([{ op: 'update_cast', cast: id, fields: { master: image.dataset.view, ...(former.length ? { images: [...member.images, ...former] } : {}) } }]);
      });
      card.querySelector('[data-add-image]').onclick = async () => { const files = await pickFiles('image/*'); if (files.length) actions.upload(files, 'cast', id); };
      card.querySelectorAll('[data-drop-image]').forEach(button => button.onclick = event => {
        event.stopPropagation();
        const images = member.images.filter(path => path !== button.dataset.dropImage);
        actions.ops([{ op: 'update_cast', cast: id, fields: { images, master: member.master === button.dataset.dropImage ? images[0] || null : member.master } }]);
      });
      card.querySelector('[data-drop-voice]')?.addEventListener('click', () => actions.ops([{ op: 'update_cast', cast: id, fields: { voice: null } }]));
      const addVoice = card.querySelector('[data-add-voice]');  // a place has none
      if (addVoice) addVoice.onclick = async () => { const files = await pickFiles(AUDIO_ACCEPT, false); if (files.length) actions.upload(files, 'cast', id); };
      card.querySelector('[data-remove]').onclick = async () => {
        if (await confirmDialog({ title: `Remove ${member.name || 'this cast member'}?`, text: 'Shots stop referencing them; their pictures stay in the production folder.', ok: 'Remove', danger: true })) actions.ops([{ op: 'remove_cast', cast: id }]);
      };
      card.ondragover = event => { if (event.dataTransfer.types.includes('Files') || event.dataTransfer.types.includes(BIN_TYPE)) { event.preventDefault(); card.classList.add('over'); } };
      card.ondragleave = () => card.classList.remove('over');
      card.ondrop = async event => {
        event.preventDefault();
        event.stopPropagation();
        card.classList.remove('over');
        document.getElementById('veil')?.classList.remove('on');
        const binId = event.dataTransfer.getData(BIN_TYPE);
        if (binId) {
          const item = state.doc.bin.find(entry => entry.id === binId);
          if (item?.kind === 'audio') actions.ops([{ op: 'update_cast', cast: id, fields: { voice: item.path } }]);
          else if (item) actions.ops([{ op: 'update_cast', cast: id, fields: { images: [...member.images, item.path], master: member.master || item.path } }]);
        } else actions.upload(event.dataTransfer.files, 'cast', id);
      };
    });
    const drop = grid.querySelector('#cast-drop');
    drop.querySelector('#cast-from-library').onclick = event => { event.stopPropagation(); copyCast(loadShelf); };
    drop.onclick = async () => { const files = await pickFiles('image/*'); for (const file of files) await actions.upload([file], 'cast'); };
    drop.ondragover = event => { event.preventDefault(); drop.classList.add('over'); };
    drop.ondragleave = () => drop.classList.remove('over');
    drop.ondrop = async event => {
      event.preventDefault(); event.stopPropagation(); drop.classList.remove('over'); document.getElementById('veil')?.classList.remove('on');
      for (const file of event.dataTransfer.files) await actions.upload([file], 'cast');
    };
  }

  render();
  return {
    update() {
      const active = document.activeElement;
      if (active && grid.contains(active) && active.matches('textarea, input')) return;
      render();
    },
    destroy() { save.flush(); },
  };
}
