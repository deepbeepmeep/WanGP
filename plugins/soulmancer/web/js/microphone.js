// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The microphone belongs to the current page. Only confirmed turns reach the server.
const release = stream => stream?.getTracks().forEach(track => track.stop());

function wav(frames, rate) {
  const size = frames.length * frames[0].length * 2;
  const bytes = new DataView(new ArrayBuffer(44 + size));
  const tag = (at, text) => [...text].forEach((letter, i) => bytes.setUint8(at + i, letter.charCodeAt(0)));
  const word = (at, n) => bytes.setUint16(at, n, true);
  const number = (at, n) => bytes.setUint32(at, n, true);
  tag(0, 'RIFF'); number(4, size + 36); tag(8, 'WAVE'); tag(12, 'fmt '); number(16, 16);
  word(20, 1); word(22, 1); number(24, rate); number(28, rate * 2); word(32, 2); word(34, 16);
  tag(36, 'data'); number(40, size);
  let at = 44;
  for (const frame of frames) for (const sample of frame) {
    bytes.setInt16(at, Math.max(-1, Math.min(1, sample)) * 32767, true);
    at += 2;
  }
  return new Blob([bytes], { type: 'audio/wav' });
}

// Count sustained, voiced sound above the recent room level. Test periodicity only
// at onset, so unvoiced consonants and short pauses can stay inside the utterance.
function voiced(frame) {
  const stride = Math.max(1, Math.round(frame.length / 160));
  for (let lag = Math.ceil(frame.length / (50 * 450 * stride)) * stride; lag <= frame.length * .6; lag += stride) {
    let cross = 0, a = 0, b = 0;
    for (let i = lag; i < frame.length; i += stride) {
      const x = frame[i], y = frame[i - lag];
      cross += x * y;
      a += x * x;
      b += y * y;
    }
    if (cross > .55 * Math.sqrt(a * b)) return true;
  }
  return false;
}

export class SpeechDetector {
  constructor() {
    this.floor = .002;
    this.reset();
  }

  reset() {
    this.frames = [];
    this.active = false;
    this.hits = this.quiet = this.longestPause = this.level = 0;
    this.recent = null;
  }

  // Only for Auto + Interrupt with short gaps enabled. Count voiced frames
  // in the last 400 ms. Require a sustained return and some change in level
  // so a few short clicks or identical beeps cannot add up to an interruption.
  speechWithGaps(level) {
    if (!this.recent) {
      this.recent = new Float32Array(20);
      this.next = this.count = this.run = 0;
    }
    if (this.recent[this.next]) this.count--;
    this.recent[this.next] = level;
    this.next = (this.next + 1) % this.recent.length;
    if (level) this.count++;
    this.run = level ? this.run + 1 : 0;
    if (this.run < 6 || this.count < 16) return false;
    let low = Infinity, high = 0;
    for (const value of this.recent) {
      if (value) low = Math.min(low, value);
      high = Math.max(high, value);
    }
    if (high < 2 * low) return false;
    // A resonating key or desk can pass the periodicity test with a low
    // rumble. Check for speech harmonics in at least half the returning run.
    let rich = 0;
    for (let i = this.frames.length - 6; i < this.frames.length; i++) {
      const frame = this.frames[i];
      let crossings = 0;
      for (let j = 1; j < frame.length; j++) {
        if ((frame[j] < 0) !== (frame[j - 1] < 0)) crossings++;
      }
      if (crossings >= 8 && crossings <= 48) rich++;
    }
    return rich >= 3;
  }

  push(frame, playing, options) {
    let energy = 0;
    for (const x of frame) energy += x * x;
    const rms = Math.sqrt(energy / frame.length);
    this.level = rms;
    this.frames.push(frame);
    if (!this.active) {
      const threshold = playing ? Math.max(.025, 4 * this.floor) : Math.max(.009, 2.8 * this.floor);
      const hit = rms > threshold && voiced(frame);
      if (hit) this.hits++;
      else {
        this.hits = Math.max(0, this.hits - 2);
        this.floor += .035 * (Math.min(.04, rms) - this.floor);
      }
      const required = playing ? (options?.interruption === 'sustained' ? 23 : 11) : 6;
      if (this.frames.length > Math.max(26, required + 15)) this.frames.shift();
      if (this.hits < required && !(playing && options?.interruption === 'gaps' && this.speechWithGaps(hit ? rms : 0))) return;
      this.active = true;
      return 'start';
    }
    if (rms < Math.max(.006, 1.8 * this.floor)) this.quiet++;
    else {
      this.longestPause = Math.max(this.longestPause, this.quiet);
      this.quiet = 0;
    }
    let wait = 33;
    if (options?.endpoint === 'quick') wait = 22;
    if (options?.endpoint === 'patient') wait = 50;
    if (options?.endpoint === 'adaptive') {
      const short = this.frames.length - this.quiet < 90;
      wait = Math.max(short ? 24 : 33, Math.min(50, this.longestPause + 15));
    }
    if (this.quiet >= wait || this.frames.length >= 1500) {
      this.frames.length -= Math.max(0, this.quiet - 8);
      return 'end';
    }
  }
}

export class Microphone {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.mode = 'manual';
    this.detector = new SpeechDetector();
  }

  select(mode) {
    this.close();
    this.mode = mode;
    this.sync();
  }

  close() {
    this.mode = 'manual';
    this.stop();
  }

  stop() {
    this.request = null;  // any permission prompt still outstanding is obsolete
    this.discard();
    if (this.node) this.node.port.onmessage = null;
    this.node = null;
    this.context?.close();
    this.context = null;
    release(this.stream);
    this.stream = null;
    this.detector = new SpeechDetector();
    this.gate = null;
    this.callbacks.update();
  }

  discard() {
    this.signal(false);
    this.callbacks.meter?.(0);
    const turn = this.turn;
    this.turn = null;
    if (turn) {
      clearTimeout(turn.confirm);
      clearInterval(turn.keepAlive);
      if (turn.recorder?.state === 'recording') turn.recorder.stop();
    }
    this.detector.reset();
  }

  sync() {
    if (this.mode === 'manual') return;
    if (!this.callbacks.available()) {
      if (this.stream || this.request) this.stop();
      return;
    }
    if (!this.stream && !this.request) this.open();
  }

  async open() {
    const request = this.request = {};
    try {
      if (this.mode !== 'manual') {
        this.context = new AudioContext();
        await this.context.resume();
        if (request !== this.request) return;
        if (!this.context.audioWorklet) throw new Error('AudioWorklet unavailable');
        await this.context.audioWorklet.addModule(new URL('./mic_frames.js', import.meta.url));
        if (request !== this.request) return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false,
      } });
      if (request !== this.request) { release(stream); return; }
      this.stream = stream;
      stream.getAudioTracks()[0].onended = () => {
        if (this.stream === stream) this.fail();
      };
      if (this.mode === 'manual') this.record();
      else {
        const node = this.node = new AudioWorkletNode(this.context, 'soulmancer-mic', { numberOfOutputs: 0 });
        node.port.onmessage = ({ data }) => { if (node === this.node) this.frame(data); };
        this.context.createMediaStreamSource(stream).connect(node);
      }
      this.request = null;
      this.callbacks.update();
    } catch {
      if (request === this.request) this.fail();
    }
  }

  fail() {
    const auto = this.mode !== 'manual';
    this.close();
    this.callbacks.error(!window.isSecureContext ? 'Open WanGP over HTTPS or on this computer to use the microphone.'
      : auto ? 'Automatic listening is unavailable. Check microphone access or use Hold to Talk.'
      : 'Could not record. Check microphone access or type a message.');
  }

  press(key) {
    if (this.turn || this.request) return;
    this.discard();
    this.turn = { key };
    if (!this.stream) this.open();
    else {
      try { this.record(); } catch { this.fail(); }
    }
  }

  record() {
    const turn = this.turn, chunks = [];
    const type = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'].find(t => MediaRecorder.isTypeSupported(t));
    const recorder = turn.recorder = new MediaRecorder(this.stream, type ? { mimeType: type } : {});
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => { if (turn === this.turn) this.fail(); };
    recorder.onstop = () => {
      if (turn !== this.turn) return;
      this.upload(turn, new Blob(chunks, { type: chunks[0]?.type || recorder.mimeType }));
    };
    recorder.start();
    turn.start = performance.now();
    turn.confirm = setTimeout(() => this.confirm(turn, true), 350);
    this.callbacks.update();
  }

  confirm(turn, interrupt) {
    if (turn !== this.turn || turn.keepAlive) return;
    if (interrupt) turn.interruption = this.callbacks.interrupt().catch(error => this.callbacks.error(error.message));
    this.callbacks.typing();
    turn.keepAlive = setInterval(this.callbacks.typing, 5000);
  }

  release(key, cancel = false) {
    const turn = this.turn;
    if (!turn || turn.key !== key || turn.sent) return;
    if (cancel || !turn.recorder || performance.now() - turn.start < 350) this.discard();
    else {
      this.confirm(turn, true);
      this.finish(turn);
      turn.recorder.stop();
    }
    if (this.mode === 'manual') {
      this.request = null;
      release(this.stream);
      this.stream = null;
    }
    this.callbacks.update();
  }

  signal(suspected) {
    if (!!this.suspected === suspected) return;
    this.suspected = suspected;
    this.callbacks.soften?.(suspected);
  }

  cancel() {
    if (!this.turn || this.turn.sent) return;
    if (this.turn.key != null) this.release(this.turn.key, true);
    else { this.discard(); this.callbacks.update(); }
  }

  frame(samples) {
    if (this.turn?.key != null || this.turn?.sent) return;
    const gate = this.callbacks.gate();
    if (gate === 'blocked' || (gate === 'playing' && this.mode !== 'interrupt')) {
      if (this.detector.frames.length) this.discard();
      if (this.gate !== gate) this.callbacks.update();
      this.gate = gate;
      return;
    }
    if (gate !== this.gate) {
      if (!this.turn) this.detector.reset();
      this.gate = gate;
      this.callbacks.update();
    }
    const options = this.callbacks.options;
    const event = this.detector.push(samples, gate === 'playing', options);
    if (options?.soften) this.signal(gate === 'playing' && !this.detector.active && this.detector.hits >= 4);
    if (options?.meter && (!this.meterAt || performance.now() - this.meterAt >= 100)) {
      this.meterAt = performance.now();
      this.callbacks.meter(this.detector.level);
    }
    if (event === 'start') {
      const turn = this.turn = {};
      this.confirm(turn, gate === 'playing');
      this.callbacks.update();
    } else if (event === 'end') {
      const turn = this.turn;
      this.finish(turn);
      this.upload(turn, wav(this.detector.frames, this.context.sampleRate));
    }
  }

  finish(turn) {
    clearTimeout(turn.confirm);
    clearInterval(turn.keepAlive);
    turn.sent = this.callbacks.begin(turn.recorder ? 0 : this.detector.quiet * .02);
  }

  async upload(turn, blob) {
    try {
      await turn.interruption;
      if (turn === this.turn && blob.size) await this.callbacks.send(blob, turn.sent);
    } catch (error) {
      if (turn === this.turn) this.callbacks.error(error.message);
    } finally {
      if (turn === this.turn) {
        this.discard();
        this.callbacks.update();
      }
    }
  }
}
