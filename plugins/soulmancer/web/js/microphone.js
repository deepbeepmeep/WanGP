// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The microphone belongs to the current page. Its sound reaches the server from the moment a voice is found or the button is held.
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

// Check periodicity at onset and for soft sounds during a possible pause.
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

// Quiet frames after which a message may be over. They stay in it: those after them are cut if it is.
const PAUSE = 8;
const MAX_LEAD = 150;  // 3 s of local audio while waiting for a clear onset
const pauseFrames = mode => mode === 'quick' ? 22 : mode === 'patient' ? 50 : mode === 'adaptive' ? 24 : 33;

// The detector's levels suit a voice around .1. They follow a quieter microphone down, by 34 dB at most.
const quietness = voice => Math.max(.02, Math.min(1, voice / .1));
const voiceLevel = levels => levels.slice().sort((a, b) => a - b)[Math.floor(levels.length * .9)];

export class SpeechDetector {
  // voices: how loud the user's last understood messages were on this microphone.
  constructor(voices = []) {
    this.voices = voices;
    this.floor = .002;
    this.reset();
  }

  reset() {
    this.frames = [];
    this.active = false;
    this.lead = this.gap = this.quiet = this.longestPause = this.level = 0;
    this.sinceSpeech = this.soft = 0;
    this.keep = PAUSE;
    this.levels = [];
    this.loudest = 0;
    this.resetOnset();
  }

  resetOnset() {
    this.hits = this.run = 0;
    this.syllables = [];
    this.recent = [];
    this.near = [];
    this.foreground = false;
    const sorted = this.voices.slice().sort((a, b) => a - b);
    this.typical = sorted[Math.floor(sorted.length / 2)] || 0;
    this.room = 0;
  }

  // Count voiced frames across syllables. Require a change in level and a
  // strong return so that clicks and steady tones cannot add up to a cut-in.
  speechWithGaps(recent, level, size, needed, returning) {
    recent.push(level);
    if (recent.length > size) recent.shift();
    if (!returning || recent.length < needed) return false;
    let count = 0, low = Infinity, high = 0;
    for (const value of recent) {
      if (!value) continue;
      count++;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
    if (count < needed || high < 2 * low) return false;
    // A resonating key or desk can pass the periodicity test with a low
    // rumble. Check for speech harmonics in at least half the last six frames.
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
    this.levels.push(rms);
    if (!this.active) {
      // Before the first message, listen for a faint voice too, but keep a character's own sound from interrupting it.
      // To interrupt, only a voice under .05 lowers the level: a soft voice on a normal microphone must not let that sound in.
      const scale = this.voices.length ? quietness(Math.max(...this.voices) * (playing ? 2 : 1)) : playing ? 1 : .05;
      const listening = Math.max(.009 * scale, 2.8 * this.floor);
      const threshold = playing ? Math.max(.025 * scale, 4 * this.floor) : listening;
      // Remember quieter syllables locally before the stronger test accepts a
      // message. A normal pause separates phrases, even if neither triggered.
      const speech = rms > Math.max(.003 * scale, 1.5 * this.floor) && voiced(frame);
      // Other people talking can pass every speech test. Once calibrated, require
      // 60 ms in the last 300 ms near this microphone's usual speaking level.
      // Retain the quieter lead-in locally, including speech before a loud vowel.
      const strong = options?.backgroundVoices === 'strong';
      if (this.typical && options?.backgroundVoices !== 'off') {
        const minimum = this.typical * (strong ? .5 : .2);
        this.near.push(speech && rms >= minimum);
        if (this.near.length > 15) this.near.shift();
        this.foreground = this.near.filter(Boolean).length >= 3;
      } else this.foreground = true;
      if (speech) {
        this.gap = 0;
        if (!this.lead) this.lead = 15;  // 300 ms before the first voiced sound
      } else if (++this.gap >= pauseFrames(options?.endpoint)) this.lead = 0;
      if (this.lead) this.lead = Math.min(MAX_LEAD, this.lead + 1);
      const hit = speech && rms > threshold;
      this.run = hit ? this.run + 1 : 0;
      if (hit) this.hits++;
      else {
        this.hits = Math.max(0, this.hits - 2);
        // During playback the threshold is four times the room level. Recover quickly after a noise burst
        // and don't let consonants between voiced frames raise the threshold against the rest of the word.
        if (playing && rms < this.floor) this.floor += .1 * (rms - this.floor);
        else if (!playing || !this.hits) this.floor += (speech ? .008 : .035) * (Math.min(.04, rms) - this.floor);
      }
      const required = playing ? (options?.interruption === 'sustained' ? 23 : 11) : rms < .009 ? 11 : 6;
      const onset = Math.max(26, required + 15);
      while (this.frames.length > Math.max(onset, this.lead)) this.frames.shift();
      // Only the onset and the rest of the message calibrate this microphone.
      // A long quiet opening would otherwise hide the level of a short command.
      while (this.levels.length > onset) this.levels.shift();
      if (this.hits < required) {
        if (!playing || options?.interruption === 'sustained') return;
        // A phrase can have plenty of speech without a single long vowel.
        // Before calibration, count 3 strong frames in the last 6, including
        // this one, if the full 220 ms of strong speech is present overall.
        // Both paths still need 360 ms of varied, voiced sound in 700 ms.
        const syllable = speech && rms > listening;
        const strongReturn = this.run >= 3 || (!this.typical && hit &&
          this.syllables.slice(-5).filter(level => level > threshold).length >= 2 &&
          this.syllables.slice(-34).filter(level => level > threshold).length >= required - 1);
        const phrase = this.speechWithGaps(this.syllables, syllable ? rms : 0, 35, 18, strongReturn);
        const gaps = options?.interruption === 'gaps' && this.speechWithGaps(this.recent, hit ? rms : 0, 20, 16, this.run >= 6);
        if (!phrase && !gaps) return;
      }
      if (!this.foreground) return;
      if (strong && this.typical) {
        // Avoid including seconds of distant conversation before and after the speaker.
        if (this.frames.length > 50) this.frames.splice(0, this.frames.length - 50);
        this.room = this.typical * .2;
        this.keep = 20;  // 400 ms for quieter word endings below the higher threshold
      }
      // The lead-in may contain the entire command. Ignore isolated peaks before a quiet voice.
      this.loudest = voiceLevel(this.levels);
      this.active = true;
      return 'start';
    }
    this.loudest = Math.max(this.loudest, rms);
    // Breath or room noise above the original floor can keep resetting the pause.
    // Count it only when soft compared with the voice, and preserve quieter voiced words.
    const quiet = Math.max(.006 * quietness(this.loudest), 1.8 * this.floor, this.room);
    const background = Math.min(.025, this.loudest / 8);
    if (rms < quiet || (rms < background && !voiced(frame))) this.quiet++;
    else {
      this.longestPause = Math.max(this.longestPause, this.quiet);
      this.quiet = 0;
    }
    // Short, faint pulses can reset every pause. Keep them in the recording
    // but give them only 240 ms extra. A strong frame or 80 ms of softer
    // speech restarts both clocks. Never finish during a possible return.
    // Include recent speech when judging a short, quiet answer like "yes".
    // Only the current message's quiet frames above may be trimmed.
    const reference = Math.max(this.loudest, ...this.voices);
    const faint = !this.quiet && rms < Math.min(.025, reference / 8);
    this.soft = faint && rms >= .006 * quietness(reference) ? this.soft + 1 : 0;
    this.sinceSpeech = this.quiet || (faint && this.soft < 4) ? this.sinceSpeech + 1 : 0;
    let wait = pauseFrames(options?.endpoint);
    if (options?.endpoint === 'adaptive') {
      const short = this.frames.length - this.quiet < 90;
      wait = Math.max(short ? wait : 33, Math.min(50, this.longestPause + 15));
    }
    this.remainingMs = 20 * Math.max(0, Math.min(wait - this.quiet, wait + 12 - this.sinceSpeech));
    if (this.quiet >= wait || (this.quiet && this.sinceSpeech >= wait + 12) || this.frames.length >= 1500) {
      const trim = Math.max(0, this.quiet - this.keep);
      this.frames.length -= trim;
      this.levels.length -= trim;
      return 'end';
    }
  }
}

export class Microphone {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.mode = 'manual';
    this.voices = [];
    this.detector = new SpeechDetector(this.voices);
  }

  select(mode) {
    this.close();
    this.mode = mode;
    this.sync();
  }

  close({ resetLevels = false } = {}) {
    // The same device name can cover a different input gain or distance in the next conversation.
    if (resetLevels) this.voices.length = 0;
    this.mode = 'manual';
    this.stop();
  }

  pause() {
    const turn = this.turn;
    if (turn) turn.paused = true;
    this.stop();
    if (turn?.live?.text && !turn.uploading) this.callbacks.recover?.(turn.live.text, true, turn.key != null);
  }

  stop() {
    this.request = null;  // any permission prompt still outstanding is obsolete
    this.discard();
    this.deafen();
    release(this.stream);
    this.stream = null;
    this.detector = new SpeechDetector(this.voices);
    this.gate = null;
    this.callbacks.update();
  }

  deafen() {
    if (this.node) this.node.port.onmessage = null;
    this.node = null;
    this.context?.close();
    this.context = null;
  }

  discard() {
    this.signal(false);
    this.callbacks.meter?.(0);
    const turn = this.turn;
    this.turn = null;
    if (turn) {
      this.unwatch(turn);
      clearTimeout(turn.confirm);
      clearInterval(turn.keepAlive);
      if (turn.recorder?.state === 'recording') turn.recorder.stop();
      turn.live?.close();
      if (turn.playback) this.callbacks.releasePlayback();
    }
    if (this.mode === 'manual') this.deafen();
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

  // What gives the microphone's sound to frame()
  async listener() {
    const context = this.context = new AudioContext();
    await context.resume();
    if (!context.audioWorklet) throw new Error('AudioWorklet unavailable');
    await context.audioWorklet.addModule(new URL('./mic_frames.js', import.meta.url));
  }

  connect(stream) {
    const node = this.node = new AudioWorkletNode(this.context, 'soulmancer-mic', { numberOfOutputs: 0 });
    node.port.onmessage = ({ data }) => { if (node === this.node) this.frame(data); };
    this.context.createMediaStreamSource(stream).connect(node);
  }

  async open() {
    const request = this.request = {};
    try {
      // A held message only needs its frames for its words while it is said. They must not make the microphone open later.
      const held = this.mode === 'manual' && this.callbacks.reads?.() ? this.listener().then(() => true, () => false) : null;
      if (this.mode !== 'manual') {
        await this.listener();
        if (request !== this.request) return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false,
      } });
      const heard = held && await held;
      if (request !== this.request) { release(stream); return; }
      this.stream = stream;
      const device = stream.getAudioTracks()[0].label;
      if (device !== this.device) {
        this.voices.length = 0;
        this.detector.resetOnset();
      }
      this.device = device;
      stream.getAudioTracks()[0].onended = () => {
        if (this.stream === stream) this.fail();
      };
      if (this.mode !== 'manual' || heard) this.connect(stream);
      if (this.mode === 'manual') this.record();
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
    if (this.node && this.callbacks.reads?.()) {
      turn.frames = [];
      turn.live = this.callbacks.live(this.context.sampleRate);
    }
    this.watch(turn);
    turn.start = performance.now();
    turn.confirm = setTimeout(() => this.confirm(turn, true), 350);
    this.callbacks.update();
  }

  // The detector gives the level while listening automatically. A held recording reads its own.
  watch(turn) {
    const context = turn.context = new AudioContext(), analyser = context.createAnalyser();
    context.createMediaStreamSource(this.stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    turn.levels = [];
    turn.meter = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      const level = Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
      turn.levels.push(level);
      this.callbacks.meter?.(level);
    }, 100);
  }

  unwatch(turn) {
    clearInterval(turn.meter);
    turn.context?.close();
    turn.context = null;
    this.callbacks.meter?.(0);
  }

  confirm(turn, interrupt) {
    if (turn !== this.turn) return;
    if (interrupt && !turn.interruption) turn.interruption = this.callbacks.interrupt().catch(error => this.callbacks.error(error.message));
    if (turn.keepAlive) return;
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
    if (this.turn?.live && this.turn.frames) {  // a held message
      this.turn.frames.push(samples);
      this.turn.live.push(this.turn.frames);
    }
    if (this.turn?.key != null || this.turn?.sent) return;
    const gate = this.callbacks.gate();
    const reply = gate === 'queued' || gate === 'playing';
    if (gate === 'blocked' || (reply && this.mode !== 'interrupt')) {
      // The avatar can start a reply while Auto Listen is still collecting
      // a message. Stop at playback, but let the user keep any visible words.
      if (this.turn?.live?.text && this.callbacks.available()) this.callbacks.recover?.(this.turn.live.text);
      if (this.detector.frames.length) this.discard();
      if (this.gate !== gate) this.callbacks.update();
      this.gate = gate;
      return;
    }
    if (gate !== this.gate) {
      // Switching between two armed states changes what can trigger a
      // message, but can happen in the middle of its first word.
      if (!this.turn) {
        if (gate === 'playing' || this.gate === 'playing') this.detector.resetOnset();
      } else if (reply) this.confirm(this.turn, true);  // a reply arrived while the user was already speaking
      this.gate = gate;
      this.callbacks.update();
    }
    const options = this.callbacks.options;
    const event = this.detector.push(samples, gate === 'playing', options);
    if (options?.soften) this.signal(gate === 'playing' && !this.detector.active && this.detector.foreground && this.detector.hits >= 4);
    if (this.callbacks.meter && (!this.meterAt || performance.now() - this.meterAt >= 100)) {
      this.meterAt = performance.now();
      this.callbacks.meter(this.detector.level);
    }
    if (event === 'start') {
      const turn = this.turn = {};
      if (this.callbacks.reads?.()) turn.live = this.callbacks.live(this.context.sampleRate);
      this.confirm(turn, reply);
      this.callbacks.update();
    }
    const { frames, quiet, keep } = this.detector, live = this.turn?.live;
    if (live && quiet < keep) live.push(frames);
    else if (live && quiet === keep) live.pause(frames, this.detector.remainingMs);
    if (event === 'end') this.sendNow();
  }

  sendNow() {
    const turn = this.turn;
    if (!turn || turn.key != null || turn.sent) return;
    this.finish(turn);
    this.callbacks.update();
    this.upload(turn, wav(this.detector.frames, this.context.sampleRate));
  }

  finish(turn) {
    this.unwatch(turn);
    clearTimeout(turn.confirm);
    clearInterval(turn.keepAlive);
    turn.sent = this.callbacks.begin(turn.recorder ? 0 : this.detector.quiet * .02);
  }

  // Remember how loud an understood message was, so that automatic listening fits this microphone.
  learn(levels) {
    if (!levels.length) return;
    this.voices.push(voiceLevel(levels));
    if (this.voices.length > 4) this.voices.shift();
  }

  async upload(turn, blob) {
    try {
      await turn.interruption;
      if (turn !== this.turn || !blob.size) return;
      turn.live?.push(turn.frames ?? this.detector.frames, true);
      turn.uploading = true;
      turn.heard = await this.callbacks.send(blob, turn.sent, turn.live);
      if (turn === this.turn && turn.heard) {
        if (turn.recorder) this.voices.length = 0;  // Hold to Talk can recalibrate after moving away from the mic.
        this.learn(turn.levels ?? this.detector.levels);
      }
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
