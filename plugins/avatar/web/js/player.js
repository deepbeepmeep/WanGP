// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The avatar on screen: its frames read from WanGP's live stream WebSocket with their times on the video's clock, its speech played on the
// same clock, both through a playout buffer: a stretch of frames (the stream's first, or the first after an idle loop) is placed once on
// the audio context's clock, its delay after its first frame came: the engine's estimate for the line (lead events: what the avatar falls
// behind over the rest of the line at its measured pace, plus a margin), LEAD before one comes. Each frame is drawn when the clock reaches it and each piece
// of speech starts there: the pieces join exactly (no gap, no overlap) and the frames keep their own pace, whatever the pace they come at.
// Between its lines the avatar stops (idle event): its last seconds of listening loop back and forth at the speed they were made, until
// new frames come, which cross-fade from the loop. When the silence was directed with one blink (event.blink), the
// stretches on either side of it loop and the blink is crossed only now and then. A pause without a loop of its own (the avatar stopped
// right after speaking: the user answered at once, another character took over) replays the avatar's last loop, kept as its spare (at
// first, the listening frames of its warmup: spare events), cross-fading from the picture; with the idle animation off, the picture holds.
// Whole lines (Line Playback, for GPUs slower than real time): the frames and speech of a line wait from its start (hold events) until it
// is made (made events) and its last frames came, then the line plays from its first words, a stretch of its own: it never stops midway.

export const audio = { context: null };

export function audioContext() {
  if (!audio.context) audio.context = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
  if (audio.context.state === 'suspended') audio.context.resume();
  return audio.context;
}

const FPS = 24;
const KEPT = 60;    // frames kept for the idle loop (a little over its two seconds)
const LEAD = 0.5;   // the playout delay before the engine's first estimate: one chunk of the model
const LATE = 0.3;   // a frame due this long ago starts a new stretch (the model stalled), the delay waited again: its speech waits for it
const FADE = 6;     // frames over which new frames cross-fade from the idle loop
const PASSES = [3, 3, 3, 3, 5, 5, 5, 7, 7, 9];  // passes over a stretch without a blink before the loop crosses the blink: mostly 3
const RELEASE = 0.3;  // whole lines: the playout delay of a line made (its frames all here, decoded as it plays)
const EPS = 0.25 / FPS;  // (video times compared across frames, speech and events)

export class AvatarPlayer {
  constructor(canvas, onFrame) {
    this.canvas = canvas;
    this.context2d = canvas.getContext('2d');
    this.onFrame = onFrame;
    this.socket = null;
    this.stream = null;
    this.base = null;     // {clock, context}: the clock time of video time 0 for the current stretch, on the audio context (or the page's clock before one exists)
    this.pending = [];    // speech arriving before the first frame of its stretch
    this.sources = new Set();  // {source, item, when, audible}: speech placed on the clock
    this.speaking = false;     // its speech is heard now (onSpeaking: the tile's speaking outline follows what is heard, not what the model makes)
    this.onSpeaking = null;
    this.onLine = null;        // onLine(line id): a line's first words are heard (the page shows its text from then on)
    this.lineAudio = new Map();  // line id -> Map(stream:time -> {when, duration}): its speech placed on the clock (a piece placed again replaces its entry)
    this.quiet = null;
    this.lead = LEAD;     // the playout delay of the next stretch (lead events)
    this.queue = [];      // {bitmap, time} decoded, drawn when the clock reaches them
    this.kept = [];       // {bitmap, time} of the last frames drawn (or passed over), the idle loop's
    this.loop = null;     // {frames, first, last, blink, after, at, left, move, progress, position, clock, until}: the idle loop, moves between video times
    this.fade = null;     // {canvas, left}: the loop's last picture, fading over the first new frames
    this.spare = null;    // {frames, first, last, blink, after}: the avatar's last idle loop (its own frames), replayed by pauses without one
    this.timer = null;
    this.decoding = Promise.resolve();
    this.hold = null;     // whole lines: {from}, the video time from which frames and speech wait for their line to be made (hold events)
    this.held = [];       // {blob, time} waiting, not decoded (a long line's pictures would take hundreds of MB)
    this.heldAudio = [];  // the speech waiting with them
    this.made = null;     // {from, to}: a line made, played once its frames up to `to` came
    this.rebase = null;   // {from}: the line let go starts a stretch of its own at its first frame, once the frames before it are drawn
    this.dropping = false;  // a line cut off before it was made: the frames and speech still coming of it are dropped until the avatar stops
    this.dropBefore = -Infinity;  // and those coming late, before the video time where it stopped
  }

  running() {
    // the clock of a stretch: the audio context once it plays (a page needs a click for it), else the page's
    return audio.context && audio.context.state === 'running' ? audio.context : null;
  }

  clock() {
    const context = this.running();
    return context ? context.currentTime : performance.now() / 1000;
  }

  connect(stream) {
    if (this.stream === stream) return;
    // a new run of the avatar (its task given back to the queue for another generation, then started again): its idle loop goes on until
    // the new stream's first frames, which cross-fade from it
    const loop = this.loop;
    this.loop = null;
    this.close();
    if (loop) {
      this.loop = { ...loop, until: -Infinity };
      this.run();
    }
    this.stream = stream;
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${scheme}://${location.host}/gradio_api/wangp_stream_ws/${stream}?times=1`);
    socket.binaryType = 'blob';
    let time = null;
    socket.onmessage = (event) => {
      if (typeof event.data === 'string') { time = JSON.parse(event.data).t; return; }
      this.receive(event.data, time);
    };
    this.socket = socket;
  }

  receive(blob, time) {
    if (time != null && time < this.dropBefore - EPS) return;
    if (this.hold && time != null && time >= this.hold.from - EPS) {
      if (!this.dropping) { this.held.push({ blob, time }); this.release(); }
      return;
    }
    this.decode(blob, time);
  }

  decode(blob, time) {
    this.decoding = this.decoding.then(async () => {
      try {
        const bitmap = await createImageBitmap(blob);
        if (this.loop && time != null && time < this.loop.until) {  // a late frame of the looped stretch (none for a spare replayed)
          if (this.loop.reused) bitmap.close(); else this.loop.frames.push({ bitmap, time });
          return;
        }
        this.queue.push({ bitmap, time });
        if (time != null && !this.rebase && (this.base === null || this.base.context !== this.running())) this.start(time);
        this.run();
      } catch { /* a frame cut short */ }
    });
  }

  setLead(event) {
    if (event.stream === this.stream) this.lead = event.lead;
  }

  holdFrom(event) {  // whole lines: what the avatar makes from event.from on waits for its line to be made (what a line cut off left before it
    if (event.stream !== this.stream) return;  // too: dropped with the listening before the line's first words)
    if (!this.hold) this.hold = { from: event.from };
    this.dropping = false;
    this.lead = RELEASE;
  }

  lineMade(event) {
    if (event.stream !== this.stream) return;
    this.made = event;
    this.release();
  }

  release() {  // the line made plays once its last frames came
    const made = this.made;
    if (!made || !this.held.some(frame => frame.time >= made.to - 1.5 / FPS)) return;
    this.made = null;
    this.rebase = { from: made.from };
    this.letGo(made.from, made.to, true);
    this.run();
  }

  letGo(from, to, restart) {
    // the frames and speech held before `to` go on (before `from`, the listening before the line's first words, they are dropped), the
    // later ones wait for the next line made; restart: the speech waits for the stretch the line starts (rebase)
    const frames = this.held.filter(frame => frame.time < to - EPS), speech = this.heldAudio.filter(item => item.t < to - EPS);
    this.held = this.held.filter(frame => frame.time >= to - EPS);
    this.heldAudio = this.heldAudio.filter(item => item.t >= to - EPS);
    this.hold = to === Infinity ? null : { from: to };
    frames.filter(frame => frame.time >= from - EPS).forEach(frame => this.decode(frame.blob, frame.time));
    speech.filter(item => item.t >= from - EPS).forEach(item => restart ? this.pending.push(item) : this.play(item));
  }

  dropLine(event) {  // a line cut off before it was made: never heard, nor what the avatar still makes of it
    if (event.stream !== this.stream || !this.hold) return;
    this.held = [];
    this.heldAudio = [];
    this.made = null;
    this.dropping = true;
  }

  start(time, ahead = this.lead) {
    // a new stretch: its first frame drawn `ahead` from now, its speech placed on the same clock (speech placed for the old stretch and
    // not started yet moves with its frames)
    const now = this.clock();
    this.base = { clock: now + ahead - time, context: this.running() };
    for (const entry of [...this.sources]) {
      if (entry.when <= now) continue;
      try { entry.source.stop(); } catch { /* ended */ }
      this.sources.delete(entry);
      this.pending.push(entry.item);
    }
    if (this.pending.length) { const pending = this.pending; this.pending = []; pending.forEach(item => this.play(item)); }
  }

  run() {
    if (!this.timer) this.timer = setInterval(() => this.tick(), 500 / FPS);
  }

  draw(bitmap) {
    const { canvas } = this;
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) { canvas.width = bitmap.width; canvas.height = bitmap.height; }
    this.context2d.drawImage(bitmap, 0, 0);
    if (this.fade) {
      this.context2d.globalAlpha = this.fade.left / (FADE + 1);
      this.context2d.drawImage(this.fade.canvas, 0, 0, canvas.width, canvas.height);
      this.context2d.globalAlpha = 1;
      if (--this.fade.left <= 0) this.fade = null;
    }
    this.onFrame?.();
  }

  keep(frame) {
    this.kept.push(frame);
    while (this.kept.length > KEPT) this.kept.shift().bitmap.close();
  }

  tick() {
    const now = this.clock();
    const queue = this.queue;
    if (this.rebase && queue.length && (queue[0].time >= this.rebase.from - EPS || this.base === null)) { this.rebase = null; this.start(queue[0].time, RELEASE); }
    if (queue.length && (queue[0].time == null || this.base !== null && now >= this.base.clock + queue[0].time)) {
      let index = 0;  // the newest frame due: those before it are passed over (a page that was hidden)
      while (index + 1 < queue.length && queue[index + 1].time != null && now >= this.base.clock + queue[index + 1].time) index++;
      queue.splice(0, index).forEach(frame => this.keep(frame));
      const frame = queue.shift();
      if (frame.time != null && now - (this.base.clock + frame.time) > LATE) this.start(frame.time);  // the model stalled: a new stretch from this frame
      if (this.loop) this.endLoop();
      this.draw(frame.bitmap);
      this.keep(frame);
      return;
    }
    const loop = this.loop;
    if (loop) {
      // each move at the speed the frames were made, forward or backward (the passes back and forth make the pause's length)
      const elapsed = Math.min(now - loop.clock, 0.25);
      loop.clock = now;
      let [from, to] = loop.move;
      loop.progress += elapsed / Math.max(Math.abs(to - from), 1 / FPS);
      while (loop.progress >= 1) { loop.progress -= 1; loop.at = to; [from, to] = loop.move = this.nextMove(loop); }
      const time = from + (to - from) * loop.progress;
      const frames = loop.frames;
      let position = loop.position;
      while (position + 1 < frames.length && frames[position + 1].time <= time + 0.5 / FPS) position++;
      while (position > 0 && frames[position].time > time + 0.5 / FPS) position--;
      if (position !== loop.position) { loop.position = position; this.draw(frames[position].bitmap); }
      return;
    }
    if (!queue.length) { clearInterval(this.timer); this.timer = null; }
  }

  nextMove(loop) {
    // without a blink: back and forth over the stretch. With one: passes back and forth over the stretch without a blink on one side of it
    // (a random odd number of them, PASSES), then a long move across the blink to the other side, and the same there
    const { first, last, blink, after, at } = loop;
    if (blink === undefined) return at === last ? [last, first] : [first, last];
    if (loop.left === 0) {
      loop.left = PASSES[Math.floor(Math.random() * PASSES.length)] - 1;
      return at === last ? [last, first] : [first, last];
    }
    loop.left--;
    return at === last ? [last, after] : at === after ? [after, last] : at === first ? [first, blink] : [blink, first];
  }

  fadeFrom() {
    // the next frames cross-fade from the picture shown now (a copy)
    if (!this.canvas.width) return;
    const copy = document.createElement('canvas');
    copy.width = this.canvas.width;
    copy.height = this.canvas.height;
    copy.getContext('2d').drawImage(this.canvas, 0, 0);
    this.fade = { canvas: copy, left: FADE };
  }

  endLoop() {
    // the new frames cross-fade from the loop's last picture; the loop's frames become the spare (a replayed spare stays one)
    this.fadeFrom();
    const loop = this.loop;
    this.loop = null;
    if (!loop.reused) this.setSpare(loop);
  }

  setSpare(loop) {
    const old = this.spare;
    this.spare = { frames: loop.frames, first: loop.first, last: loop.last, blink: loop.blink, after: loop.after };
    if (old && old.frames !== loop.frames) old.frames.forEach(frame => frame.bitmap.close());
  }

  dropSpare() {  // the character took other images (a show): its spare, made before, would bring the old setting back
    const spare = this.spare;
    this.spare = null;
    if (spare && !(this.loop && this.loop.frames === spare.frames)) spare.frames.forEach(frame => frame.bitmap.close());
  }

  replay(event) {
    // a pause without a loop of its own: the spare loops, cross-fading from the picture
    const spare = this.spare;
    this.fadeFrom();
    this.loop = { ...spare, at: spare.last, left: PASSES[Math.floor(Math.random() * PASSES.length)] - 1, progress: 0, position: spare.frames.length - 1,
                  clock: this.clock(), until: event.to, reused: true };
    this.loop.move = this.nextMove(this.loop);
    this.draw(spare.frames.at(-1).bitmap);
    this.run();
  }

  captureSpare(event) {
    // the listening frames of the avatar's warmup (once drawn): its spare until a pause makes a loop of its own (copies: drawn frames go)
    if (event.stream !== this.stream || this.spare) return;
    let tries = 0;
    const check = async () => {
      if (this.stream !== event.stream || this.spare) return;
      if (!(this.kept.length && this.kept.at(-1).time >= event.to - 1.5 / FPS) && ++tries <= 100) { setTimeout(check, 50); return; }
      const frames = this.kept.filter(frame => frame.time != null && frame.time >= event.from - 1e-3 && frame.time < event.to);
      if (frames.length < 6) return;
      const copies = (await Promise.all(frames.map(frame => createImageBitmap(frame.bitmap).then(bitmap => ({ bitmap, time: frame.time }), () => null)))).filter(Boolean);
      if (this.spare || copies.length < 6) { copies.forEach(frame => frame.bitmap.close()); return; }
      this.spare = { frames: copies, first: copies[0].time, last: copies.at(-1).time };
    };
    check();
  }

  idle(event) {
    if (event.stream !== this.stream) return;
    if (this.hold) {  // whole lines: the avatar stopped, what it made up to there plays on (a line made still waiting for its last frames first);
      const made = this.made, from = this.hold.from;  // what comes after waits on (a line begun: the warmup's own stop comes after its hold)
      if (made && made.to <= event.to + EPS) { this.made = null; this.rebase = { from: made.from }; this.letGo(made.from, made.to, true); }
      if (!this.dropping) this.letGo(-Infinity, event.to, false);
      else this.dropBefore = event.to;  // (its last chunk's frames can come after the stop)
      this.dropping = false;
      this.hold = { from: Math.max(from, event.to) };
    }
    // its frames are still on their way (the stream paces them, the buffer holds them a chunk): the loop starts once the stretch's last frame is drawn
    const start = () => {
      if (this.loop || this.queue.length) return;
      const frames = event.loop === false ? [] : this.kept.filter(frame => frame.time != null && frame.time >= event.from - 1e-3 && frame.time < event.to);
      this.base = null;  // the stream's clock stops: the next frames start a new stretch
      if (frames.length < 6) {  // no loop of its own: the spare plays, or the picture holds (idle animation off)
        if (event.animate !== false && this.spare) this.replay(event);
        return;
      }
      const first = frames[0].time, last = frames.at(-1).time;
      let [blink, after] = event.blink || [];
      if (!(blink > first && after < last)) blink = after = undefined;
      this.loop = { frames, first, last, blink, after, at: last, left: PASSES[Math.floor(Math.random() * PASSES.length)] - 1, progress: 0, position: frames.length - 1, clock: this.clock(), until: event.to };
      this.loop.move = this.nextMove(this.loop);
      this.kept = this.kept.filter(frame => !frames.includes(frame));  // the loop owns them now
      this.run();
    };
    const last = () => this.kept.length && this.kept.at(-1).time >= event.to - 1.5 / FPS;
    let tries = 0;
    // (whole lines: a line can take far longer than 5 s to play out)
    const check = () => { if (this.stream !== event.stream) return; if (last() || ++tries > 100 && (!this.queue.length || tries > 2400)) start(); else setTimeout(check, 50); };
    check();
  }

  play(item) {
    if (item.stream !== this.stream) return;
    if (this.hold && item.t >= this.hold.from - EPS) { if (!this.dropping) this.heldAudio.push(item); return; }
    audioContext();
    if (this.base === null || this.base.context === null || this.base.context !== this.running()) { this.pending.push(item); return; }  // placed again by its next frame
    const context = audio.context;
    const bytes = Uint8Array.from(atob(item.pcm), c => c.charCodeAt(0));
    const samples = new Int16Array(bytes.buffer, 0, bytes.length >> 1);
    const buffer = context.createBuffer(1, samples.length, item.rate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    const when = this.base.clock + item.t;
    const late = context.currentTime - when;
    if (item.line) {  // (a piece come too late counts too: the line's text keeps its speech's place, it would stop before its end)
      if (!this.lineAudio.has(item.line)) this.lineAudio.set(item.line, new Map());
      this.lineAudio.get(item.line).set(`${item.stream}:${item.t}`, { when, duration: buffer.duration });
    }
    if (late >= buffer.duration) return;  // its frames are gone already
    if (late > 0) source.start(0, late); else source.start(when);
    const entry = { source, item, when, audible: false };
    entry.timer = setTimeout(() => { entry.audible = true; this.audible(); if (item.line) this.onLine?.(item.line); }, Math.max(0, when - context.currentTime) * 1000);
    this.sources.add(entry);
    source.onended = () => { clearTimeout(entry.timer); this.sources.delete(entry); this.audible(); };
  }

  linePlayed(line) {
    // the seconds of a line's speech heard so far (what was skipped, come too late, counts: the text keeps the speech's place)
    const pieces = this.lineAudio.get(line);
    if (!pieces || !audio.context) return 0;
    const now = audio.context.currentTime;
    let played = 0;
    for (const { when, duration } of pieces.values()) played += Math.min(duration, Math.max(0, now - when));
    return played;
  }

  forgetLine(line) {
    this.lineAudio.delete(line);
  }

  audible() {  // whether its speech is heard now; a gap shorter than 0.3 s (the joint between two pieces) keeps it speaking
    const now = [...this.sources].some(entry => entry.audible);
    clearTimeout(this.quiet);
    if (now && !this.speaking) { this.speaking = true; this.onSpeaking?.(true); }
    else if (!now && this.speaking) this.quiet = setTimeout(() => { this.speaking = false; this.onSpeaking?.(false); }, 300);
  }

  silence() {
    this.sources.forEach(entry => { clearTimeout(entry.timer); try { entry.source.stop(); } catch { /* ended */ } });
    this.sources.clear();
    this.pending = [];
    this.audible();
  }

  close() {
    if (this.socket) { this.socket.onmessage = null; try { this.socket.close(); } catch { /* closed */ } }
    this.socket = null;
    this.stream = null;
    this.base = null;
    this.pending = [];
    this.sources.forEach(entry => clearTimeout(entry.timer));
    clearTimeout(this.quiet);
    if (this.speaking) { this.speaking = false; this.onSpeaking?.(false); }
    clearInterval(this.timer);
    this.timer = null;
    if (this.loop && !this.loop.reused) this.loop.frames.forEach(frame => frame.bitmap.close());
    this.loop = null;
    this.fade = null;
    [...this.kept, ...this.queue].forEach(frame => frame.bitmap.close());
    this.kept = [];
    this.queue = [];
    this.held = [];
    this.heldAudio = [];
    this.made = this.hold = this.rebase = null;
    this.dropping = false;
    this.dropBefore = -Infinity;
  }
}
