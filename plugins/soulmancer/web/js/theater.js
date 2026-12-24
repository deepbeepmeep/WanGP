// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

// Keep this dialog outside the live stage. Seat changes can redraw the entire player.
export function editLine(entry, esc, icon, cast, transcribe) {
  const note = entry.role === 'director';
  const insert = cast !== null;
  const types = [['line','Character line'],['direction','Direct a line'],['image','Image'],['video','Video'],['music','Music']];
  const choices = insert ? `<div class="play-pair">
    <label class="field"><span class="label">Insert after this line</span><select name="insert_kind" class="select">
      ${types.map(([key,label])=>`<option value="${key}">${label}</option>`).join('')}
    </select></label>
    <label class="field" id="insert-actor"><span class="label">Speaker</span><select name="actor" class="select">
      ${cast.map(a=>`<option value="${esc(a.id)}" ${a.id===entry.avatar ? 'selected' : ''}>${esc(a.name)}</option>`).join('')}
    </select></label>
  </div>` : '';
  const dialog = document.createElement('dialog');
  dialog.id = 'play-dialog';
  dialog.setAttribute('aria-labelledby','retake-heading');
  dialog.innerHTML = `<form>
    <div class="modal-head"><h2 id="retake-heading">${note ? 'Edit direction' : (insert ? 'Insert after ' : 'Retake · ') + esc(entry.name)}</h2></div>
    <div class="modal-body">
      ${choices}
      ${note ? '<div class="hint">Save the revised note to keep the current performance, or replay from here to change what happens next.</div>' :
        insert ? `<div class="insert-context">${esc(entry.text)}</div>` : `<div class="hint">Only this line will change. ${entry.chapter ? 'The actor will use the setting, clothes and props saved for this line.' : 'This older production only has the last saved appearance.'}</div>`}
      <label class="field"><span class="label" id="insert-label">${note ? 'Direction' : 'New line'}</span><textarea name="text" class="textarea" maxlength="2000">${insert ? '' : esc(entry.text)}</textarea></label>
      <div class="row"><button type="button" class="btn" id="play-record">${icon('mic')} Record instead</button>
        <button type="button" class="btn ghost" id="play-clear" hidden>Restore text</button></div>
      <audio controls hidden></audio>
      <div class="hint" id="insert-hint">Review and edit the transcription before saving.${note ? '' : ' Add cues like [whisper] or [excited] for the actor.'}</div>
    </div>
    <div class="play-error" role="alert"></div>
    <div class="modal-foot"><button type="button" class="btn ghost" id="play-cancel">Cancel</button>
      <button class="btn primary" type="submit">${note ? 'Save note' : insert ? 'Insert line' : 'Replace line'}</button>
      ${note ? '<button class="btn" name="redirect" type="submit">Replay from here</button>' : ''}</div></form>`;
  document.body.append(dialog);
  const form = dialog.querySelector('form'), text = form.elements.text;
  const audio = form.querySelector('audio'), record = form.querySelector('#play-record'), clear = form.querySelector('#play-clear');
  const submit = form.querySelector('[type=submit]'), error = form.querySelector('.play-error');
  const kind = form.elements.insert_kind;
  function refreshInsert() {
    const line = kind.value === 'line', directed = kind.value === 'direction';
    form.querySelector('#insert-actor').hidden = !(line || directed);
    form.elements.actor.disabled = !(line || directed);
    form.querySelector('#insert-label').textContent = line ? 'New line' : 'Director’s request';
    form.querySelector('#insert-hint').textContent = line ? 'Type or record the words to speak in the selected voice. The following lines stay in place.' :
      directed ? 'Describe what the speaker should say. The actor will play one line based on the dialogue so far.' :
      'Describe the ' + kind.value + ' to generate with your default template. It will play here in the exported show.';
    submit.textContent = line ? 'Insert line' : directed ? 'Generate line' : 'Generate ' + kind.value;
    text.maxLength = line || directed ? 2000 : 1600;
  }
  if (insert) {
    kind.onchange = refreshInsert;
    refreshInsert();
  }
  let stream, recorder, result, timer, original;
  function busy(value) {
    text.disabled = value;
    for (const button of form.querySelectorAll('[type=submit]')) button.disabled = value;
  }
  function release() {
    clearTimeout(timer);
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    recorder = null;
  }
  function reset() {
    audio.pause();
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.removeAttribute('src');
    audio.hidden = clear.hidden = true;
    record.disabled = false;
    busy(false);
    record.innerHTML = icon('mic') + ' Record instead';
  }
  clear.onclick = () => { reset(); text.value = original; text.focus(); };
  record.onclick = async () => {
    if (recorder) {
      record.disabled = true;
      recorder.stop();
      return;
    }
    reset();
    error.textContent = '';
    original = text.value;
    record.disabled = true;
    busy(true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:true});
      if (!dialog.open) return release();
      recorder = new MediaRecorder(stream);
      const chunks = [];
      recorder.ondataavailable = event => chunks.push(event.data);
      recorder.onstop = async () => {
        if (!dialog.open || !recorder) return;
        const type = recorder.mimeType;
        const file = new File(chunks, 'line.' + (type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm'), {type});
        release();
        audio.src = URL.createObjectURL(file);
        audio.hidden = false;
        record.textContent = 'Transcribing…';
        try {
          const words = await transcribe(file);
          if (!dialog.open) return;
          text.value = words;
          clear.hidden = false;
        } catch (e) {
          error.textContent = e.message || 'Could not transcribe this recording. Try again or type your line.';
        } finally {
          if (dialog.open) {
            busy(false);
            record.disabled = false;
            record.textContent = 'Record again';
            text.focus();
          }
        }
      };
      recorder.start();
      text.disabled = true;
      record.disabled = false;
      record.innerHTML = icon('stop') + ' Stop recording';
      timer = setTimeout(() => recorder?.state === 'recording' && record.click(), 60000);
    } catch (e) {
      release();
      reset();
      error.textContent = e.message || 'Could not open the microphone.';
    }
  };
  form.onsubmit = event => {
    event.preventDefault();
    if (submit.disabled) return;
    if (!text.value.trim()) { error.textContent = 'Enter or record a line.'; return; }
    if (text.value.length > text.maxLength) { error.textContent = 'Shorten the request to ' + text.maxLength + ' characters.'; return; }
    result = new FormData(form);
    if (event.submitter?.name === 'redirect') result.set('redirect','1');
    if (insert && form.elements.actor.disabled) result.set('actor','');
    dialog.close();
  };
  form.querySelector('#play-cancel').onclick = () => dialog.close();
  return new Promise(resolve => {
    dialog.onclose = () => { release(); reset(); dialog.remove(); resolve(result); };
    dialog.showModal();
    text.select();
  });
}

// Setup and review are separate from the live player. Keep an open draft intact across session updates.
// Keep one textarea in the form, whether it is pinned under the preview or floating beside it.
function bindFeedback(dialog) {
  const panel = dialog.querySelector('.play-feedback');
  const handle = panel.querySelector('.feedback-handle');
  const field = panel.querySelector('textarea');
  const dock = panel.querySelector('.feedback-dock');
  const toggle = panel.querySelector('.feedback-toggle');
  let drag;

  function move(x, y) {
    const bounds = panel.getBoundingClientRect();
    panel.style.left = Math.max(8, Math.min(x, innerWidth - bounds.width - 8)) + 'px';
    panel.style.top = Math.max(8, Math.min(y, innerHeight - bounds.height - 8)) + 'px';
  }
  const fit = () => {
    if (panel.classList.contains('floating')) move(panel.offsetLeft, panel.offsetTop);
  };
  const observer = new ResizeObserver(fit);
  observer.observe(panel);
  window.addEventListener('resize', fit);
  dialog.addEventListener('close', ()=>{
    observer.disconnect();
    window.removeEventListener('resize', fit);
  }, {once:true});

  dock.onclick = () => {
    const floating = panel.classList.toggle('floating');
    dock.textContent = floating ? 'Dock' : 'Float';
    dock.title = floating ? 'Dock below the preview' : 'Float beside the preview';
    if (floating) {
      handle.tabIndex = 0;
      handle.title = 'Drag or use the arrow keys to move';
      const footer = dialog.querySelector('.modal-foot').getBoundingClientRect();
      move(innerWidth - panel.offsetWidth - 14, footer.top - panel.offsetHeight - 8);
    } else {
      handle.removeAttribute('tabindex');
      handle.removeAttribute('title');
      panel.style.left = panel.style.top = '';
    }
  };
  toggle.onclick = () => {
    field.hidden = !field.hidden;
    toggle.setAttribute('aria-expanded', String(!field.hidden));
    toggle.title = field.hidden ? 'Expand feedback' : 'Collapse feedback';
    toggle.setAttribute('aria-label', toggle.title);
    if (!field.hidden) field.focus({preventScroll:true});
  };
  handle.onpointerdown = e => {
    if (e.button || !panel.classList.contains('floating')) return;
    const rect = panel.getBoundingClientRect();
    drag = {x:e.clientX - rect.left, y:e.clientY - rect.top};
    handle.setPointerCapture(e.pointerId);
  };
  handle.onpointermove = e => {
    if (drag && handle.hasPointerCapture(e.pointerId)) move(e.clientX - drag.x, e.clientY - drag.y);
  };
  handle.onlostpointercapture = () => { drag = null; };
  handle.onkeydown = e => {
    const delta = {ArrowLeft:[-16,0],ArrowRight:[16,0],ArrowUp:[0,-16],ArrowDown:[0,16]}[e.key];
    if (!delta) return;
    e.preventDefault();
    move(panel.offsetLeft + delta[0], panel.offsetTop + delta[1]);
  };
}

export function openTheater(context) {
  const {state, call, esc, icon, toast, start, end, view, remove, audioContext} = context;
  if (document.getElementById('play-dialog')) return;
  const session = state.session;
  let review = session?.alive && session.theater?.phase === 'review' ? session.theater : null;
  const draft = review?.draft;
  const dialog = document.createElement('dialog');
  dialog.id = 'play-dialog';
  dialog.setAttribute('aria-labelledby', 'play-heading');
  const field = (label, body) => `<label class="field"><span class="label">${label}</span>${body}</label>`;
  const option = (value, label, selected) => `<option value="${esc(value)}" ${value === selected ? 'selected' : ''}>${esc(label)}</option>`;
  const range = (name, title, min, max, step, value) => field(title, `<div class="row"><input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${value}"><output></output></div>`);
  const input = (name, value, max) => `<input class="input" name="${name}" maxlength="${max}" required value="${esc(value)}">`;
  const area = (name, value, max) => `<textarea class="textarea" name="${name}" maxlength="${max}" required>${esc(value)}</textarea>`;
  const selection = state.config.mode === 'group' ? state.config.group : [state.config.solo];
  const base = draft && `api/theater/${encodeURIComponent(session.conversation)}`;
  const assetUrl = (i,item) => `${base}/cast/${i+1}/${item}?revision=${review.revision}`;
  const note = (slot,item,placeholder) => {
    const comment = review.changes.find(c=>c.slot===slot && c.item===item)?.comment || '';
    return `<textarea class="textarea play-comment" data-slot="${slot}" data-item="${item}" maxlength="1000" rows="2"
      aria-label="Requested ${item} changes" placeholder="${esc(placeholder)}">${esc(comment)}</textarea>`;
  };
  function asset(i,item) {
    const source = review.assets[i][item], portrait = item === 'portrait', missing = source === 'missing';
    const name = esc(draft.cast[i].character);
    const avatar = state.avatars.find(a=>a.id===review.slots[i]);
    const url = source !== 'usual' ? assetUrl(i,item) : portrait ? avatar.portrait_url :
      avatar.voice === 'sample' ? avatar.voice_sample_url : `assets/voices/${avatar.voice}.mp3`;
    const label = portrait ? 'portrait' : 'voice';
    const preview = portrait ? `<img src="${esc(url)}" alt="Portrait of ${name}">` :
      `<audio controls preload="metadata" src="${esc(url)}" aria-label="Voice sample for ${name}"></audio>`;
    return `<div class="play-asset ${portrait ? 'face' : 'sound'}" data-item="${item}">
      <div class="asset-label">${missing ? 'Missing' : source === 'usual' ? 'Usual' : source === 'uploaded' ? 'Uploaded' : 'Generated'} ${label}</div>
      ${missing ? `<div class="play-empty">${icon(portrait ? 'plus' : 'mic')} No ${label}</div>` : preview}
      <div class="row">
        <input type="file" hidden accept="${portrait ? 'image/*' : '.wav,.mp3,.flac,.ogg,.m4a,.webm,.mp4'}">
        <button type="button" class="btn small" data-upload="${item}" title="Upload ${label} for ${name}" aria-label="Upload ${label} for ${name}">${icon('clip')} Upload</button>
        ${missing ? '' : `<button type="button" class="btn small icon ghost" data-purge="${item}" title="Remove ${label} for this production" aria-label="Remove ${label} for ${name}">${icon('trash')}</button>`}
      </div>
    </div>`;
  }
  const actorTab = (role,i) => `<button type="button" class="btn small" role="tab" id="actor-tab-${i}"
    aria-controls="actor-panel-${i}" aria-selected="${i===0}" tabindex="${i===0 ? 0 : -1}"><span>${esc(role.character)}</span></button>`;
  const actor = (role,i) => `<article class="play-actor" data-actor="${i+1}" id="actor-panel-${i}"
      role="tabpanel" aria-labelledby="actor-tab-${i}" ${i===0 ? '' : 'hidden'}>
    <div class="play-name"><b>${esc(role.character)}</b>${review.slots[i] ? '' : '<small>Created for this production</small>'}</div>
    <div class="play-audition">${asset(i,'portrait')}
      <div class="play-sound">${asset(i,'voice')}
        ${field('Audition text',`<textarea class="textarea" name="sample${i}" maxlength="500" rows="3"
          placeholder="Leave blank for Deepy to write the next audition">${esc(role.sample_text || '')}</textarea>`)}
      </div>
    </div>
    <div class="gap-notes">
      ${note(i+1,'portrait','Portrait changes for Deepy (optional)')}
      ${note(i+1,'voice','Voice changes for Deepy (optional)')}
    </div>
    <details class="play-notes" open><summary>Character details</summary>
      ${field('Character',input('character'+i,role.character,60))}
      ${field('Personality',area('personality'+i,role.personality,state.personalityChars))}
      ${note(i+1,'personality','Personality changes for Deepy (optional)')}
      ${field('Portrait description',area('portrait'+i,role.portrait,1200))}
      ${field('Voice description',area('description'+i,role.voice_description || '',800))}
      <small>Descriptions and audition text apply to new previews. Remove the portrait or voice above to generate a replacement.</small>
    </details>
  </article>`;
  const suggestions = !draft ? '' : `<section class="play-props">
    <div class="label">Suggested props</div>
    ${draft.props.length ? `<small>Choose which props to generate. They will appear in Stage references below.</small>
      ${draft.props.map((prop,i) => `<div class="prop-choice">
        <label class="row"><input type="checkbox" data-prop="${i+1}" ${review.changes.some(c=>c.item==='prop' && c.slot===i+1) ? 'checked' : ''}>
          <b>${esc(prop.label)}</b><small></small></label>
        <div class="muted">${esc(prop.description)}</div>
        ${note(i+1,'prop','Changes for this prop (optional)')}
      </div>`).join('')}` : `<button type="submit" class="btn small" id="play-suggest">Suggest props</button>`}
  </section>`;
  const references = `<section><div class="row"><b>Stage references</b><div class="grow"></div><button type="button" class="btn small" id="play-add">${icon('plus')} Add images</button></div>
    <input type="file" id="stage-images" accept="image/*" hidden multiple><div id="play-images"></div>
    <small>Optional props, scenery or clothing. Up to six images, 12 MB each.</small></section>`;
  dialog.innerHTML = `<form>
    <div class="modal-head">${icon('book')}<h2 id="play-heading">${draft ? 'Review the production' : 'Create a Production'}</h2><div class="grow"></div>
      <span class="label">${draft ? '2' : '1'} / 2</span><button type="button" class="btn ghost icon" aria-label="Close">${icon('x')}</button></div>
    <div class="modal-body">${draft ? `

      ${field('Title',input('title',draft.title,150))}
      ${field('Story',area('story',draft.story,3000))}
      ${field('Chapters and key events · one per line',area('chapters',draft.chapters.join('\n'),9600))}
      ${suggestions}
      ${references}
      <section><div class="label">Cast · changes apply to this production only</div>
        <div class="muted">Remove a portrait or voice to replace it. Upload your own or let Deepy fill the gaps. Voice samples need at least 3 seconds of speech.</div>
        <div class="play-tabs" role="tablist" aria-label="Cast">${draft.cast.map(actorTab).join('')}</div>
        ${draft.cast.map(actor).join('')}</section>` : `
      <div id="play-history"><select class="select" aria-label="Saved productions"><option value="">New production</option></select></div>
      <small id="play-source"></small>
      ${field('Story guidelines',`<textarea class="textarea" name="brief" autofocus required maxlength="4000" placeholder="A lighthouse keeper and a robot find a compass that points to yesterday. A mystery with a comic twist…"></textarea>`)}
      <label class="row">Dialogue style <select class="select" name="dialogue_style">
        <option value="natural">Natural</option><option value="cinematic">Cinematic</option>
        <option value="theatrical">Theatrical</option><option value="literary">Literary</option>
        <option value="custom">Custom</option>
      </select></label>
      <textarea class="textarea" name="custom_style" aria-label="Custom dialogue style" maxlength="500" hidden
        placeholder="How should the characters speak? For example, dry wit and short, awkward pauses."></textarea>
      <label class="row"><input name="prepare_notes" type="checkbox" checked>Prepare continuity notes</label>
      <small>Adds one writing step after review to plan revelations, relationships and scenery. Dialogue stays improvised.</small>
      <div class="play-pair">${range('seconds','Target duration',30,300,30,90)}${range('count','Actors · up to 3 on stage',1,8,1,Math.max(2,selection.length))}</div>
      <section><div class="label">Cast</div><div id="play-cast"></div>
        <small>Names apply only to this production. Leave a name blank to keep an avatar’s name or let Deepy infer a new character’s name from the description.</small></section>
      <div class="play-pair">${range('backgrounds','Background variation',0,4,1,1)}${range('costumes','Costume variation',0,4,1,0)}</div>
      <small>Controls optional changes. Story events and director requests can still change the setting or costumes.</small>
      <label class="row">Card transitions <select class="select" name="card_motion">
        <option value="cinematic">Cinematic</option><option value="manga">Manga</option><option value="off">Off</option>
      </select></label>
      <small>Cinematic slides cards into place. Manga brings them forward with a burst of speed lines. Off uses straight cuts and full-screen media.</small>
      <label class="row"><input name="draft_video" type="checkbox">Preview quality</label>
      <small>Maximum Speed skips refinement and upscaling. The browser enlarges the quarter-size video. Re-render the finished production in Ultra from Export.</small>
      <label class="row"><input name="cutaways" type="checkbox">Let Deepy add cutaways</label>
      <small>Stage images, videos or music between lines. These take extra time to generate. Ask for a specific shot in the story or during the performance.</small>`}
      ${draft ? '' : references}
      ${draft ? '' : '<div class="muted">Deepy prepares the story, voices and portraits before review.</div>'}
    </div>
    ${draft ? `<section class="play-feedback" aria-label="Review comments">
      <div class="row">
        <label class="feedback-handle" for="play-feedback">Feedback for Deepy</label>
        <button type="button" class="btn small ghost feedback-dock" title="Float beside the preview">Float</button>
        <button type="button" class="btn small icon feedback-toggle" title="Collapse feedback" aria-label="Collapse feedback" aria-controls="play-feedback" aria-expanded="true">${icon('chevron')}</button>
      </div>
      <textarea id="play-feedback" name="feedback" class="textarea" maxlength="3000" rows="2"
        placeholder="Request changes to the story, cast, voices, portraits or props. Everything else stays as reviewed.">${esc(review.feedback || '')}</textarea>
    </section>` : ''}
    <div class="play-error" role="alert"></div>
    ${draft ? '<div id="play-missing" role="status"></div>' : ''}
    <div class="modal-foot"><button type="button" class="btn ghost" id="play-cancel">${review?.resumed ? 'Discard edits' : draft ? 'Cancel production' : 'Cancel'}</button>
      ${draft ? '' : '<button type="button" class="btn" id="play-reset" title="Clear the story, cast, settings and stage references">Reset</button><div class="grow"></div>'}
      ${draft ? `<button id="play-save" class="btn" type="submit" formnovalidate title="Save and close this review. Resume it later from Saved productions.">Save draft</button>
        <button id="play-fill" class="btn" type="submit">Fill gaps with Deepy</button>` : ''}
      <button id="play-submit" type="submit" class="btn primary">${draft ? icon('play')+' Start production' : 'Write story'}</button></div></form>`;
  document.body.append(dialog);
  const form = dialog.querySelector('form'), controls = form.elements;
  const errorNote = form.querySelector('.play-error');
  const value = name => controls.namedItem(name).value.trim();
  const files = [];
  let template = '', busy = false;
  dialog.querySelector('.modal-head button').onclick = () => dialog.close();
  form.querySelector('#play-cancel').onclick = () => { dialog.close(); if (draft) end(); };
  dialog.onclose = () => {
    for (const item of files) if (item.file) URL.revokeObjectURL(item.url);
    dialog.querySelectorAll('audio').forEach(player => player.pause());
    dialog.remove();
    if (state.session?.alive && state.session.theater?.phase === 'review' &&
        (!draft || state.session.theater.revision !== review.revision)) openTheater(context);
  };
  const picker = form.querySelector('#stage-images');
  form.querySelector('#play-add').onclick = () => picker.click();
  function addImage(file, reference, source=0) {
    if (files.length >= 6 || file?.size > 12*1024**2) { errorNote.textContent = 'Choose up to six images, 12 MB each.'; return; }
    const url = file ? URL.createObjectURL(file) : `${base}/reference/${source}?revision=${review.revision}`;
    const item = {file,url,source,suggestion:reference?.suggestion || 0}, row = document.createElement('div');
    row.className = 'row play-image';
    row.innerHTML = `<img src="${url}" alt=""><select class="select" aria-label="Image use"><option value="kept_prop">Prop</option><option value="background">Scenery</option><option value="garment">Costume</option></select>
      <input class="input" aria-label="Description" maxlength="100"><button type="button" class="btn ghost icon" aria-label="Remove image">${icon('trash')}</button>`;
    row.querySelector('input').value = reference?.label ?? file.name.replace(/\.[^.]+$/,'').slice(0,100);
    if (reference) row.querySelector('select').value = reference.kind;
    row.querySelector('button').onclick = () => {
      row.remove();
      if (file) URL.revokeObjectURL(item.url);
      files.splice(files.indexOf(item),1);
      if (draft) refreshReview();
    };
    form.querySelector('#play-images').append(row);
    files.push(Object.assign(item,{row}));
    if (draft) refreshReview();
  }
  picker.onchange = () => {
    for (const file of picker.files) addImage(file);
    picker.value = '';
  };
  if (!draft) {
    const slots = form.querySelector('#play-cast');
    for (let i=0;i<Number(controls.namedItem('count').max);i++) {
      slots.insertAdjacentHTML('beforeend',`<div class="casting-row">
        <b>${i+1}</b>
        <select class="select" name="slot${i}" aria-label="Actor ${i+1}"><option value="">Deepy creates</option>
          ${state.avatars.map(a=>option(a.id,a.name,selection[i])).join('')}</select>
        <input class="input" name="name${i}" aria-label="Character name ${i+1}" maxlength="60" placeholder="Character name (optional)">
        <input class="input" name="role${i}" aria-label="Role description ${i+1}" maxlength="400" placeholder="Role description (optional)">
      </div>`);
    }
    form.querySelectorAll('input[type=range]').forEach(slider => {
      slider.oninput = () => {
        const n = Number(slider.value);
        const label = slider.name === 'seconds' ? `${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}` :
          slider.name === 'count' ? String(n) : ['None','Low','Medium','High','Very high'][n];
        slider.nextElementSibling.textContent = label;
        slider.setAttribute('aria-valuetext',label);
        if (slider.name === 'count') [...slots.children].forEach((el,i)=>el.hidden=i>=n);
      };
      slider.oninput();
    });
    let edited = false, setupRevision = 0;
    form.addEventListener('input', () => { edited = true; });
    const history = form.querySelector('#play-history'), submit = form.querySelector('[type=submit]');
    const select = history.querySelector('select');
    function clearImages() {
      for (const item of files.splice(0)) { URL.revokeObjectURL(item.url); item.row.remove(); }
    }
    function showStyle() {
      const custom = controls.dialogue_style.value === 'custom';
      controls.custom_style.hidden = !custom;
      controls.custom_style.required = custom;
    }
    controls.dialogue_style.onchange = showStyle;
    function resetSetup() {
      if (busy) return;
      // Discard any previous-request or template response still in flight.
      ++setupRevision;
      edited = true;
      template = '';
      slots.oninput = controls.brief.oninput = controls.namedItem('count').onchange = null;
      form.reset();
      showStyle();
      clearImages();
      select.value = '';
      select.disabled = false;
      history.removeAttribute('data-draft');
      const actions = history.querySelector('.row');
      if (actions) actions.hidden = true;
      for (const slot of slots.querySelectorAll('select')) {
        slot.value = '';
        slot.options[0].textContent = 'Deepy creates';
      }
      controls.namedItem('count').value = 2;
      form.querySelectorAll('input[type=range]').forEach(slider => slider.oninput());
      submit.hidden = submit.disabled = false;
      submit.textContent = 'Write story';
      errorNote.textContent = form.querySelector('#play-source').textContent = '';
      form.querySelector('.modal-body').scrollTop = 0;
      controls.brief.focus({preventScroll:true});
    }
    form.querySelector('#play-reset').onclick = resetSetup;
    if (context.blank) resetSetup();
    async function fillSetup(id, inputs, revision, source=null) {
      const images = await Promise.all(inputs.references.map(async (_,i) => {
        const response = await fetch(`api/theater/${encodeURIComponent(id)}/reference/${i+1}`);
        if (!response.ok) throw Error('A reference image from this production is missing.');
        return new File([await response.blob()], 'stage.jpg', {type:'image/jpeg'});
      }));
      if (!dialog.open || revision !== setupRevision || (!source && edited)) return;
      template = source ? id : '';
      controls.brief.value = inputs.brief;
      controls.dialogue_style.value = inputs.dialogue_style || 'natural';
      controls.custom_style.value = inputs.custom_style || '';
      controls.prepare_notes.checked = inputs.prepare_notes !== false;
      showStyle();
      controls.card_motion.value = inputs.card_motion || 'cinematic';
      controls.draft_video.checked = !!inputs.draft_video;
      controls.cutaways.checked = !!inputs.cutaways;
      for (const field of ['seconds','count','backgrounds','costumes']) {
        const input = controls.namedItem(field);
        input.value = field === 'count' ? inputs.cast.length : inputs[field];
        input.oninput();
      }
      [...slots.children].forEach((el,i) => {
        el.querySelector('select').value = state.avatars.some(a=>a.id===inputs.cast[i]) ? inputs.cast[i] : '';
        controls.namedItem('name'+i).value = source?.characters[i] || inputs.casting?.[i]?.name || '';
        controls.namedItem('role'+i).value = inputs.casting?.[i]?.description || '';
      });
      clearImages();
      images.forEach((file,i)=>addImage(file,inputs.references[i]));
      form.querySelector('#play-source').textContent = source ?
        `Starting a new production from “${source.title}”. Keep the premise, cast size and role descriptions to reuse the outline.` :
        'Filled from your last request. Deepy will write a new story.';
      const label = () => {
        const reuse = template && value('brief') === inputs.brief && +value('count') === inputs.cast.length &&
          inputs.cast.every((_,i)=>value('role'+i)===(inputs.casting?.[i]?.description || ''));
        submit.textContent = reuse ? 'Review production' : 'Write story';
        [...slots.querySelectorAll('select')].forEach((el,i) => {
          el.options[0].textContent = reuse && source.characters[i] && !inputs.cast[i] ? `${source.characters[i]} · Created for this production` : 'Deepy creates';
        });
      };
      slots.oninput = label;
      controls.brief.oninput = label;
      controls.namedItem('count').onchange = label;
      label();
    }
    if (!context.templateId && !context.blank) call('GET','api/theater/previous').then(previous => {
      if (previous.inputs && !edited) return fillSetup(previous.id,previous.inputs,setupRevision);
    }).catch(error=>{ if (!edited) errorNote.textContent=error.message; });
    call('GET','api/theater').then(items => {
      const plays = items.filter(p => !p.free_stage);
      if (!plays.length) return;
      const label = p => p.review_draft ? `Draft · ${p.title}` :
        `${p.draft_video ? 'Preview quality · ' : ''}${p.title || 'Unfinished production'} · ${p.lines} lines`;
      select.insertAdjacentHTML('beforeend',plays.map(p=>option(p.id,label(p))).join(''));
      history.insertAdjacentHTML('beforeend',`
        <div class="row" hidden><button type="button" class="btn small primary" id="play-resume" hidden>Resume</button>
        <button type="button" class="btn small" id="play-open">Open performance</button>
        <button type="button" class="btn small" id="play-copy">Use as template</button>
        <button type="button" class="btn small danger" id="play-delete">Delete</button></div>`);
      const actions = history.querySelector('.row');
      const selected = () => plays.find(p=>p.id === select.value);
      select.onchange = () => {
        if (!select.value && template) return resetSetup();
        actions.hidden = !select.value;
        const saved = !!selected()?.review_draft;
        history.toggleAttribute('data-draft',saved);
        submit.hidden = submit.disabled = saved;
        history.querySelector('#play-resume').hidden = !saved;
        history.querySelector('#play-open').hidden = history.querySelector('#play-copy').hidden = saved;
      };
      history.querySelector('#play-resume').onclick = async () => {
        if (busy) return;
        const body = new FormData();
        body.set('conversation',select.value);
        busy = form.querySelector('#play-reset').disabled = select.disabled = submit.disabled = actions.hidden = true;
        errorNote.textContent = '';
        try {
          await start(body,true);
          dialog.close();
        } catch (e) {
          busy = form.querySelector('#play-reset').disabled = select.disabled = actions.hidden = false;
          errorNote.textContent = e.message;
        }
      };
      history.querySelector('#play-open').onclick = () => { dialog.close(); view(selected()); };
      history.querySelector('#play-copy').onclick = async () => {
        const id = select.value;
        const revision = ++setupRevision;
        edited = true;
        select.disabled = submit.disabled = true;
        actions.hidden = true;
        errorNote.textContent = '';
        try {
          const source = await call('GET',`api/theater/${encodeURIComponent(id)}/template`);
          if (revision === setupRevision) await fillSetup(id,source.inputs,revision,source);
        } catch (e) { if (revision === setupRevision) errorNote.textContent = e.message; }
        finally { if (revision === setupRevision) select.disabled = submit.disabled = actions.hidden = false; }
      };
      if (context.templateId && !edited && plays.some(p=>p.id === context.templateId)) {
        select.value = context.templateId;
        select.onchange();
        history.querySelector('#play-copy').click();
      }
      history.querySelector('#play-delete').onclick = async () => {
        const play = selected();
        const confirmation = window.wangpConfirm({title:'Delete this production?', danger:true, confirmText:'Delete',
          message:(play.review_draft ? `The draft of “${play.title}”, including its saved previews and feedback, will be deleted permanently.` :
            `“${play.title}” and its saved cast, transcript, recordings and exports will be deleted permanently.`) + ' Its workspace entry will also be removed.'});
        // Native modals make all controls outside the dialog inert, including a body-level confirmation.
        const popup = document.querySelector('.wangp-confirm-backdrop');
        dialog.append(popup);
        popup.querySelector('button').focus();
        if (!await confirmation) return;
        try {
          await remove(play.id);
          select.selectedOptions[0].remove();
          select.value = '';
          if (template === play.id) {
            template = '';
            controls.brief.oninput();
            form.querySelector('#play-source').textContent = 'The settings remain editable. Deepy will write a new story.';
          }
          select.onchange();
        } catch (e) { errorNote.textContent = e.message; }
      };
    }).catch(error=>toast(error.message,'error'));
  } else {
    bindFeedback(dialog);
    errorNote.textContent = review.error;
    review.references.forEach((ref,i)=>addImage(null,ref,i+1));
    const tabs = [...form.querySelectorAll('.play-tabs [role=tab]')];
    const panels = [...form.querySelectorAll('.play-actor')];
    function selectActor(index) {
      panels.forEach((card,i) => {
        if (i !== index && !card.hidden) card.querySelector('audio')?.pause();
        card.hidden = i !== index;
        tabs[i].tabIndex = i === index ? 0 : -1;
        tabs[i].setAttribute('aria-selected', String(i === index));
      });
    }
    tabs.forEach((tab,i) => {
      tab.onclick = () => selectActor(i);
      tab.onkeydown = e => {
        const next = {ArrowLeft:(i+tabs.length-1)%tabs.length, ArrowRight:(i+1)%tabs.length, Home:0, End:tabs.length-1}[e.key];
        if (next === undefined) return;
        e.preventDefault();
        selectActor(next);
        tabs[next].focus();
      };
      controls.namedItem('character'+i).oninput = e => {
        const name = e.target.value.trim() || `Actor ${i+1}`;
        panels[i].querySelector('.play-name b').textContent = tab.querySelector('span').textContent = name;
      };
    });
    let revealing = false;
    form.addEventListener('invalid', e => {
      if (revealing) return;
      revealing = true;
      setTimeout(()=>{ revealing = false; },0);
      const panel = e.target.closest('.play-actor');
      if (panel) selectActor(panels.indexOf(panel));
      const details = e.target.closest('details');
      if (details) details.open = true;
    },true);
    form.addEventListener('play',e=>{
      for (const player of form.querySelectorAll('audio')) if (player!==e.target) player.pause();
    },true);
    form.addEventListener('input',refreshReview);
    form.addEventListener('click',e=>{
      const upload = e.target.closest('[data-upload]');
      if (upload) upload.closest('.play-asset').querySelector('input').click();
      const purge = e.target.closest('[data-purge]');
      if (purge) editAsset(purge.closest('.play-asset'));
    });
    form.addEventListener('change',e=>{
      if (e.target.closest('.play-asset') && e.target.files?.length) editAsset(e.target.closest('.play-asset'),e.target.files[0]);
    });
    refreshReview();
  }

  function refreshReview() {
    let count = 0;
    for (const field of form.querySelectorAll('.gap-notes textarea')) {
      field.hidden = review.assets[+field.dataset.slot-1][field.dataset.item] !== 'missing';
      if (!field.hidden) count++;
    }
    form.querySelectorAll('.play-tabs [role=tab]').forEach((tab,i) => {
      const missing = Object.values(review.assets[i]).includes('missing');
      tab.toggleAttribute('data-missing',missing);
      tab.title = missing ? 'Missing portrait or voice' : '';
    });
    const selected = [...form.querySelectorAll('[data-prop]')];
    for (const box of selected) {
      const current = files.some(f=>f.suggestion===+box.dataset.prop && f.row.querySelector('select').value==='kept_prop');
      box.closest('label').querySelector('small').textContent = current ? 'Regenerate' : 'Generate';
      box.closest('.prop-choice').querySelector('textarea').hidden = !box.checked;
      box.disabled = busy;
    }
    const props = selected.filter(box=>box.checked).length;
    const notes = value('feedback') || [...form.querySelectorAll('.play-comment')].some(el=>!el.hidden && el.value.trim());
    const update = form.querySelector('#play-fill');
    form.querySelector('#play-save').disabled = busy;
    update.disabled = busy || !(count || notes || props);
    update.textContent = notes ? 'Update with Deepy' : count ? 'Fill gaps with Deepy' : props ? 'Generate selected props' : 'Update with Deepy';
    form.querySelector('#play-submit').disabled = !!(busy || count || notes || props);
    form.querySelector('#play-missing').textContent = count ? `${count} missing · Upload replacements or let Deepy fill the gaps.` :
      notes || props ? 'Apply your requests before beginning.' : '';
    for (const control of form.querySelectorAll('[data-upload],[data-purge]')) control.disabled = busy;
  }

  async function editAsset(box,file) {
    if (busy) return;
    busy = true;
    refreshReview();
    errorNote.textContent = '';
    const i = +box.closest('.play-actor').dataset.actor-1, item = box.dataset.item;
    const body = new FormData();
    if (file) body.set('file',file);
    box.querySelector('audio')?.pause();
    try {
      review = await call(file ? 'POST' : 'DELETE',assetUrl(i,item),file ? body : undefined);
      if (session.conversation !== state.session?.conversation || !dialog.open) return;
      state.session.theater = review;
      box.outerHTML = asset(i,item);
      if (file) form.querySelector(`textarea[data-slot="${i+1}"][data-item="${item}"]`).value = '';
    } catch (e) {
      box.querySelector('input').value = '';
      errorNote.textContent = e.message;
    } finally { busy = false; refreshReview(); }
  }

  form.onsubmit = async e => {
    e.preventDefault();
    const submit = e.submitter || form.querySelector('#play-submit');
    if (busy || submit.disabled) return;
    audioContext();
    busy = true;
    if (draft) refreshReview();
    else form.querySelector('#play-reset').disabled = true;
    submit.disabled = true;
    errorNote.textContent = '';
    const body = new FormData();
    try {
      const refs = files.map(({row,source,suggestion})=>({suggestion,kind:row.querySelector('select').value,label:row.querySelector('input').value,
        ...(source ? {source} : {})}));
      for (const {file} of files) if (file) body.append('images',file);
      if (draft) {
        const outline = {title:value('title'),story:value('story'),chapters:value('chapters').split('\n').map(s=>s.trim()).filter(Boolean),
          cast:review.draft.cast.map((r,i)=>({character:value('character'+i),voice:r.voice,personality:value('personality'+i),
            voice_description:value('description'+i),sample_text:value('sample'+i),portrait:value('portrait'+i)}))};
        body.set('conversation',session.conversation);
        body.set('revision',String(review.revision));
        body.set('outline',JSON.stringify(outline));
        body.set('stage',JSON.stringify({references:refs}));
        const save = submit.id === 'play-save';
        if (save) body.set('save_draft','true');
        if (save || submit.id === 'play-fill' || submit.id === 'play-suggest') {
          const changes = [...form.querySelectorAll('.play-comment')].filter(el=>!el.hidden && (el.value.trim() || el.dataset.item==='prop'))
            .map(el=>({slot:+el.dataset.slot,item:el.dataset.item,comment:el.value.trim()}));
          body.set('revisions',JSON.stringify({changes,feedback:value('feedback'),suggest:submit.id==='play-suggest'}));
        }
        await call('POST','api/theater/approve',body);
        if (save) toast('Draft saved. Resume it from Saved productions.');
      } else {
        const settings = {brief:value('brief'), seconds:+value('seconds'), cast:Array.from({length:+value('count')},(_,i)=>value('slot'+i)),
          casting:Array.from({length:+value('count')},(_,i)=>({name:value('name'+i),description:value('role'+i)})),
          dialogue_style:value('dialogue_style'),custom_style:value('dialogue_style') === 'custom' ? value('custom_style') : '',
          prepare_notes:controls.prepare_notes.checked,
          draft_video:controls.draft_video.checked, cutaways:controls.cutaways.checked, card_motion:value('card_motion'),
          backgrounds:+value('backgrounds'),costumes:+value('costumes'),references:refs};
        if (template) body.append('template',template);
        body.append('settings',JSON.stringify(settings));
        await start(body);
      }
      dialog.close();
    } catch (error) {
      busy=false;
      if (!draft) form.querySelector('#play-reset').disabled = false;
      submit.disabled=false;
      if (draft) refreshReview();
      errorNote.textContent=error.message;
    }
  };
  dialog.showModal();
}
