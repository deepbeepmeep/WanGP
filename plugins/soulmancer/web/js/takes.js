// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import { Microphone } from './microphone.js';

// The recording stays in this form until the user asks for analysis or lip sync.
let closeRecording, suspendRecording;
export function suspendTake() {
  suspendRecording?.();
}

export function releaseTake() {
  suspendTake();
  suspendRecording = null;
  closeRecording?.();
  closeRecording = null;
}

function audioFile(blob) {
  const ext = blob.type.includes('mp4') ? 'm4a' : blob.type.includes('ogg') ? 'ogg' : 'webm';
  return new File([blob], 'take.' + ext, { type: blob.type });
}

function recordingButton(button, accept, error) {
  let timer;
  const recorder = new Microphone({
    update() {
      const turn = recorder.turn;
      button.textContent = !turn ? 'Record' : turn.sent ? 'Saving…' : turn.recorder ? 'Stop Recording' : 'Cancel';
      if (turn?.recorder && !turn.sent && !timer) timer = setTimeout(stop, 59500);
      if (!turn || turn.sent) { clearTimeout(timer); timer = null; }
    },
    begin: () => Date.now(), typing() {}, interrupt: async () => {}, error,
    send: async blob => accept(audioFile(blob)),
  });
  const stop = () => recorder.release('take');
  button.onclick = () => recorder.turn ? stop() : recorder.press('take');
  suspendRecording = () => recorder.close();
  return recorder;
}

async function sampleReport(file) {
  if (file.size > 12 * 2**20) return 'Preview check skipped for files over 12 MB.';
  const ctx = new OfflineAudioContext(1, 1, 16000);
  const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
  const samples = buffer.getChannelData(0).subarray(0, 60 * buffer.sampleRate);
  const levels = [];
  let clips = 0;
  for (let i=0; i<samples.length; i+=320) {
    const end = Math.min(samples.length, i+320);
    let sum = 0;
    for (let j=i; j<end; j++) {
      sum += samples[j] ** 2;
      if (Math.abs(samples[j]) > .995) clips++;
    }
    levels.push(Math.sqrt(sum / (end-i)));
  }
  levels.sort((a,b) => a-b);
  const low = levels[Math.floor(.1*levels.length)], high = levels[Math.floor(.9*levels.length)];
  const active = levels.filter(x => x > Math.max(.005, high * .08)).length * .02;
  const tips = [];
  if (clips > .001*samples.length) tips.push('Possible clipping. Reduce the input level.');
  if (high < .018) tips.push('Very quiet. Move closer to the microphone.');
  if (active < 3) tips.push('Too little audible material. Aim for 10–30 seconds of clear speech.');
  if (low > .008 && low > .22*high) tips.push('Few quiet gaps. Check for background noise or music.');
  return `${buffer.duration.toFixed(1)} s recorded · ~${active.toFixed(1)} s audible. ${tips.join(' ') || 'No obvious level problems.'}`;
}

export function sampleTools(root, setFile, getFile, error) {
  const box = root.querySelector('#sample-tools');
  box.innerHTML = `<div class="row"><button class="btn small" id="sample-record">Record</button>
    <button class="btn small" id="sample-check">Check Sample</button></div>
    <div class="muted">Try reading “Today the sun came through the window, and for a moment the whole room felt like summer.”</div>
    <div class="muted" role="status"></div>`;
  const report = box.querySelector('[role=status]');
  const check = box.querySelector('#sample-check');
  const recorder = recordingButton(box.querySelector('#sample-record'), file => {
    setFile(file);
    report.textContent = 'Listen with the Sample button before saving.';
  }, error);
  check.onclick = async () => {
    if (recorder.turn) return error('Stop recording before checking the sample.');
    check.disabled = true;
    try {
      const file = await getFile();
      report.textContent = file ? await sampleReport(file) : 'Record or upload a sample first.';
    } catch { report.textContent = 'This browser could not decode the sample for a level check.'; }
    finally { check.disabled = false; }
  };
}

export function editTake({root, cast, esc, draft, retake=false, error, analyze, submit, close}) {
  root.innerHTML = `<div class="modal-back"><div class="modal take-modal" role="dialog" aria-modal="true" aria-labelledby="take-title">
    <div class="modal-head"><h2 id="take-title">Say Exactly</h2></div>
    <div class="modal-body">
      <div class="seg" id="take-modes">${[['type','Type'],['script','Script'],['audio','Lip Sync']].map(([id,label]) =>
        `<button data-take="${id}">${label}</button>`).join('')}</div>
      <label id="take-who"><span class="label">Speaker</span><select id="take-speaker" class="select">${cast.map(a =>
        `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join('')}</select></label>
      <div id="take-recording">
        <div class="row"><button class="btn" id="take-record">Record</button><label class="btn">Choose Audio<input id="take-file" class="hidden" type="file" accept="audio/*,.webm"></label></div>
        <audio id="take-preview" controls></audio>
        <div class="muted">Up to 60 seconds and 32 MB.</div>
        <label class="field"><span class="label">Voice</span>
          <select class="select" id="take-voice">
            <option value="audio">Keep Original Voice</option>
            <option value="voice">Use Avatar Voice</option>
          </select>
        </label>
      </div>
      <label><span id="take-label" class="label"></span><textarea id="take-text" class="textarea" rows="5" maxlength="4000"></textarea></label>
      <div id="take-info" class="muted" role="status"></div>
      <label><span class="label">Facial direction (optional)</span><input id="take-action" class="input" maxlength="500" placeholder="Smiles and glances to the left"></label>
      <div class="muted">${retake ? 'This take will replace the selected line on the timeline.' : 'The take will be added to the timeline for replay and export.'}</div>
    </div>
    <div class="modal-foot"><button class="btn ghost" id="take-cancel">Back</button><div class="grow"></div>
      <button class="btn primary" id="take-submit">Perform</button></div>
    </div></div>`;
  const el = id => root.querySelector('#take-' + id);
  const preview = el('preview'), text = el('text'), speaker = el('speaker'), action = el('action');
  if (retake) {
    el('title').textContent = 'Retake';
    speaker.disabled = true;
    root.querySelector('[data-take=script]').hidden = true;
  }
  action.value = draft.action || '';
  if (cast.some(a => a.id === draft.speaker)) speaker.value = draft.speaker;
  action.oninput = () => draft.action = action.value;
  speaker.onchange = () => draft.speaker = speaker.value;
  const button = el('submit'), voice = el('voice');
  let pending;
  text.oninput = () => draft[draft.mode] = text.value;
  function showFile(file) {
    if (draft.file !== file) {
      delete draft.voice;
      delete draft.prepared;
    }
    if (preview.src) URL.revokeObjectURL(preview.src);
    draft.file = file;
    preview.hidden = !file;
    if (file) preview.src = URL.createObjectURL(file);
    if (draft.mode === 'voice') refresh();
  }
  const recorder = recordingButton(el('record'), showFile, error);
  const cancel = () => { pending?.abort(); recorder.close(); preview.pause(); };
  suspendRecording = cancel;
  closeRecording = () => { if (preview.src) URL.revokeObjectURL(preview.src); };
  el('file').onchange = e => { if (e.target.files[0]) { cancel(); showFile(e.target.files[0]); } };
  const names = cast.map(a=>a.name);
  function refresh() {
    const value = draft.mode;
    const script = value === 'script', transfer = value === 'voice', audio = value === 'audio' || transfer;
    const prepare = transfer && !draft.prepared;
    el('recording').hidden = !audio;
    if (audio) voice.value = value;
    el('who').hidden = script;
    text.parentElement.hidden = prepare;
    el('label').textContent = script ? 'One line per speaker' : transfer ? 'Words and delivery cues' : audio ? 'Transcript for captions (optional)' : 'Words to speak';
    text.value = draft[value] || '';
    text.placeholder = script ? names.map(name => name + ': [happy] Hello!').join('\n') : audio ? 'Enter the spoken words' : '[excited] What a beautiful day!';
    el('info').textContent = script ? 'Start each line with a cast name and a colon. Available speakers include ' + names.join(', ') + '.'
      : prepare ? 'Whisper will transcribe the recording and Soulmancer will suggest delivery cues. Review the script before performing.'
      : transfer ? 'Correct the words and cues, then perform in the selected character’s voice. Timing and expression are approximate.'
      : audio ? 'Keep the original sound and expression. The transcript only supplies captions.' : 'Use voice cues such as [happy], [whisper] or [pause] between phrases.';
    button.textContent = prepare ? 'Prepare Script' : retake ? 'Replace Line' : 'Perform';
    root.querySelectorAll('[data-take]').forEach(b=>b.classList.toggle('on',b.dataset.take===(audio ? 'audio' : value)));
  }
  function mode(value) {
    cancel();
    draft.mode = value;
    refresh();
  }
  voice.onchange = () => mode(voice.value);
  root.querySelectorAll('[data-take]').forEach(b=>b.onclick=()=>mode(b.dataset.take === 'audio' ? voice.value : b.dataset.take));
  showFile(draft.file);
  mode(draft.mode || 'type');
  el('cancel').onclick=close;
  button.onclick=async () => {
    if (recorder.turn) return error('Finish recording first.');
    preview.pause();
    if (draft.mode === 'voice' && !draft.prepared) {
      if (!draft.file) return error('Record or choose audio first.');
      pending = new AbortController();
      const {signal} = pending;
      const inputs = root.querySelectorAll('[data-take], #take-record, #take-file, #take-voice, #take-submit');
      inputs.forEach(input => input.disabled = true);
      button.textContent = 'Preparing Script…';
      el('info').textContent = 'Transcribing and measuring delivery. The first run may need to load Whisper.';
      try {
        const script = await analyze(draft.file, signal);
        if (signal.aborted || !button.isConnected) return;
        draft.voice = script;
        draft.prepared = true;
      } catch (e) {
        if (!signal.aborted) error(e.message);
      } finally {
        pending = null;
        inputs.forEach(input => input.disabled = false);
        if (button.isConnected) {
          refresh();
          if (draft.prepared) text.focus();
        }
      }
      return;
    }
    const audio = draft.mode === 'audio';
    if (audio ? !draft.file : !text.value.trim()) return error(audio ? 'Record or choose audio first.' : 'Enter the words to speak.');
    const form = new FormData();
    form.set('speaker',speaker.value);
    form.set('action',action.value);
    form.set('text',text.value);
    form.set('script',String(draft.mode === 'script'));
    if (audio) form.set('file',draft.file);
    button.disabled = true;
    try { await submit(form); if (button.isConnected) close(); }
    catch (e) { error(e.message); }
    finally { button.disabled = false; }
  };
}
