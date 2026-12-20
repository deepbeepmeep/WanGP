// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Only loaded on the Studio start screen. Both launchers enter the same stage.
export async function bindStudio(library, context) {
  const {call, esc, icon, toast, dayText, view, start, openPlay, remove} = context;
  let blank = false;
  document.getElementById('free-stage').onclick = () => openFreeStage(context, blank);
  document.getElementById('play-setup').onclick = () => openPlay('', blank);
  const productions = await call('GET', 'api/studio');
  if (!library.isConnected) return;
  library.insertAdjacentHTML('beforeend', `<div class="row"><select class="select" aria-label="Saved productions">
    <option value="">New production</option>
    ${productions.map(p => `<option value="${esc(p.id)}">${p.review_draft ? 'Draft · ' : ''}${esc(p.title || 'Untitled')} · ${esc(dayText(p.updated))}</option>`).join('')}
    </select><button class="btn" id="studio-reset" title="Clear the selection and start with a blank setup">Reset</button></div>
    <div class="studio-info muted" role="status"></div><div class="start-actions" hidden>
      <button class="btn primary" id="studio-resume">${icon('play')} Resume</button>
      <button class="btn" id="studio-view">View &amp; export</button>
      <button class="btn" id="studio-copy">Use as template</button>
      <button class="btn ghost icon" id="studio-delete" aria-label="Delete production" title="Delete production">${icon('trash')}</button>
    </div>`);
  const select = library.querySelector('select'), selected = () => productions.find(p => p.id === select.value);
  const reset = library.querySelector('#studio-reset'), info = library.querySelector('.studio-info');
  const resume = library.querySelector('#studio-resume'), show = library.querySelector('#studio-view');
  const copy = library.querySelector('#studio-copy'), trash = library.querySelector('#studio-delete');
  select.onchange = () => {
    const p = selected();
    library.querySelector('.start-actions').hidden = !p;
    if (!p) {
      info.textContent = blank ? 'Setup cleared. Choose how to start above.' :
        productions.length ? 'Choose a saved production here or start a new one above.' : 'Your drafts and recordings will appear here.';
      return;
    }
    show.hidden = !!p.review_draft;
    copy.hidden = !!p.free_stage || !!p.review_draft;
    info.textContent = [p.free_stage ? 'Free Stage' : 'Story',
      p.review_draft ? 'In review' : p.lines === 1 ? '1 line' : p.lines + ' lines', p.draft_video && 'Preview quality'].filter(Boolean).join(' · ');
  };
  reset.onclick = () => {
    blank = true;
    select.value = '';
    select.onchange();
  };
  select.onchange();
  show.onclick = () => view(selected());
  copy.onclick = () => openPlay(selected().id);
  resume.onclick = async () => {
    reset.disabled = select.disabled = resume.disabled = show.disabled = copy.disabled = trash.disabled = true;
    try { await start(selected().id); }
    catch (error) { toast(error.message, 'error'); }
    finally { reset.disabled = select.disabled = resume.disabled = show.disabled = copy.disabled = trash.disabled = false; }
  };
  trash.onclick = async () => {
    const p = selected();
    if (!await window.wangpConfirm({title:'Delete production?', danger:true, confirmText:'Delete',
      message:`“${p.title}” and its saved cast, transcript and recordings will be deleted permanently. Its workspace entry will also be removed.`})) return;
    try { await remove(p.id); } catch (error) { toast(error.message, 'error'); }
  };
}

function openFreeStage({state, esc, icon, start}, blank) {
  if (document.getElementById('play-dialog')) return;
  const dialog = document.createElement('dialog');
  dialog.id = 'play-dialog';
  dialog.setAttribute('aria-labelledby','free-heading');
  const cast = blank ? [] : [...(state.config.mode === 'group' ? state.config.group : [state.config.solo])];
  dialog.innerHTML = `<form id="free-form">
    <div class="modal-head">${icon('mic')}<h2 id="free-heading">Free Stage</h2><div class="grow"></div>
      <button class="btn ghost icon" type="button" aria-label="Close">${icon('x')}</button></div>
    <div class="modal-body">
      <label class="field"><span class="label">Production name</span><input class="input" name="title" maxlength="150" placeholder="Use the cast’s names"></label>
      <section><div class="label">Cast</div><div class="picker">${state.avatars.map(a =>
        `<button type="button" class="pick" data-actor="${esc(a.id)}"><img alt="" src="${esc(a.portrait_url)}"><span>${esc(a.name)}</span><b></b></button>`).join('')}</div>
        <small>Choose up to eight actors in order. The first three start on stage.</small></section>
      <label class="studio-auto"><input type="checkbox" name="preview">Preview quality · Render in Ultra later</label>
      <details><summary>Transitions and stage references</summary>
        <label class="field"><span class="label">Card motion</span><select name="motion" class="select">
          <option value="off">Off</option><option value="cinematic">Cinematic</option><option value="manga">Manga</option></select></label>
        <label class="btn small">Add images<input type="file" id="free-images" multiple accept="image/*" hidden></label>
        <small>Up to six images for the director to use on request.</small><div id="free-refs"></div>
      </details>
    </div>
    <div class="play-error" role="alert"></div>
    <div class="modal-foot"><button type="button" class="btn" id="free-reset">Reset</button><small>Actors wait for your first line or direction.</small><div class="grow"></div>
      <button class="btn primary" type="submit">${icon('play')} Start</button></div>
  </form>`;
  const form = dialog.querySelector('form'), submit = form.querySelector('[type=submit]');
  const error = form.querySelector('.play-error'), actors = [...form.querySelectorAll('[data-actor]')];
  const update = () => {
    for (const button of actors) {
      const n = cast.indexOf(button.dataset.actor) + 1;
      button.classList.toggle('on',!!n);
      button.setAttribute('aria-pressed',String(!!n));
      button.querySelector('b').textContent = n || '';
    }
    submit.disabled = !cast.length;
  };
  for (const button of actors) button.onclick = () => {
    error.textContent = '';
    const id = button.dataset.actor, i = cast.indexOf(id);
    if (i >= 0) cast.splice(i,1);
    else if (cast.length < 8) cast.push(id);
    else error.textContent = 'Choose up to eight actors.';
    update();
  };
  update();
  const refs = form.querySelector('#free-refs');
  const reset = form.querySelector('#free-reset');
  reset.onclick = () => {
    form.reset();
    cast.length = 0;
    refs.replaceChildren();
    form.querySelector('details').open = false;
    error.textContent = '';
    update();
    form.elements.namedItem('title').focus();
  };
  form.querySelector('#free-images').onchange = e => {
    for (const file of e.target.files) {
      if (refs.children.length === 6 || file.size > 12*1024**2) {
        error.textContent = 'Choose up to six images of up to 12 MB each.';
        break;
      }
      const row = document.createElement('div');
      row.className = 'row';
      row.file = file;
      row.innerHTML = `<select class="select" aria-label="Use image as"><option value="kept_prop">Prop</option>
        <option value="background">Setting</option><option value="garment">Clothing</option></select>
        <input class="input grow" aria-label="Description" maxlength="100" value="${esc(file.name.replace(/\.[^.]+$/, '').slice(0,100))}">
        <button type="button" class="btn ghost icon" aria-label="Remove image">${icon('trash')}</button>`;
      row.querySelector('button').onclick = () => row.remove();
      refs.append(row);
    }
    e.target.value = '';
  };
  form.onsubmit = async e => {
    e.preventDefault();
    if (submit.disabled) return;
    const data = new FormData(form);
    for (const id of cast) data.append('cast',id);
    data.set('references', JSON.stringify([...refs.children].map(row => {
      data.append('images',row.file);
      return {kind:row.querySelector('select').value,label:row.querySelector('input').value};
    })));
    reset.disabled = submit.disabled = true;
    try { await start(data); dialog.close(); }
    catch (e) { error.textContent = e.message; reset.disabled = submit.disabled = false; }
  };
  dialog.onclose = () => dialog.remove();
  dialog.querySelector('[aria-label=Close]').onclick = () => dialog.close();
  document.body.append(dialog);
  dialog.showModal();
}
