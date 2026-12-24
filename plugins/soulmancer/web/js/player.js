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

export const audio = { context: null, paused: false, resuming: false };

// Only automatic interruption with softening enabled routes sources through a gain node.
export function softenPlayback(enabled, suspected = false) {
  const context = audio.context;
  if (!context) return;
  if (enabled && !audio.output) {
    audio.output = context.createGain();
    audio.output.connect(context.destination);
  }
  if (!audio.output) return;
  const gain = audio.output.gain;
  gain.cancelScheduledValues(context.currentTime);
  gain.setTargetAtTime(enabled && suspected ? .35 : 1, context.currentTime, .025);
  if (!enabled) audio.output = null; // scheduled sounds finish at full volume
}

export function setPlaybackPaused(paused) {
  if (paused === audio.paused) return;
  audio.paused = paused;
  const context = audio.context;
  if (!context) return;
  if (paused) {
    audio.resuming = false;
    context.suspend();
  } else {
    // resume() is asynchronous. Keep the frozen media clock until the browser
    // starts it again. Switching to page uptime here makes queued frames late.
    audio.resuming = true;
    context.resume().finally(() => { if (context.state === 'running') audio.resuming = false; });
  }
}

export function audioContext() {
  if (!audio.context) {
    audio.context = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
    if (audio.paused) audio.context.suspend();
  }
  // Audio chunks keep arriving during Pause. Never enqueue another suspend for each chunk.
  if (!audio.paused && !audio.resuming && audio.context.state === 'suspended') audio.context.resume();
  return audio.context;
}

const FPS = 24;
const KEPT = 60;    // frames kept for the idle loop (a little over its two seconds)
const CHUNK = 12 / FPS;
const LEAD = CHUNK;   // the playout delay before the engine's first estimate: one chunk of the model
const LATE = 0.3;   // a frame due this long ago starts a new stretch (the model stalled), the delay waited again: its speech waits for it
const FADE = 6;     // frames over which new frames cross-fade from the idle loop
const PASSES = [3, 3, 3, 3, 5, 5, 5, 7, 7, 9];  // passes over a stretch without a blink before the loop crosses the blink: mostly 3

const NO_PICTURE = { close() {} };  // audio only: the stream's times keep the clock, nothing is drawn
const EPS = 0.25 / FPS;  // (video times compared across frames, speech and events)

// Estimate the first audible speech. Two adjacent 5 ms windows above -46 dBFS
// ignore isolated clicks. Only the optional microphone timing readout uses this.
function speechOffset(buffer) {
  const samples = buffer.getChannelData(0);
  const size = Math.max(1, Math.round(buffer.sampleRate * .005));
  let previous = false;
  for (let i = 0; i + size <= samples.length; i += size) {
    let sum = 0;
    for (let j = i; j < i + size; j++) sum += samples[j] * samples[j];
    const sound = sum >= size * .005 ** 2;
    if (sound && previous) return (i - size) / buffer.sampleRate;
    previous = sound;
  }
  return Infinity;
}

// Shared by the cast. Control events preserve the script order even though JPEGs
// arrive on different sockets. Only a source that actually played can pass the turn.
export class SpeechQueue {
  constructor(done) {
    this.lines = new Map();
    this.done = done;
  }

  add(id, avatar) {
    if (!this.lines.has(id)) this.lines.set(id, { avatar, played: 0 });
  }

  first() { return this.lines.keys().next().value; }
  blocked(id) { return id && this.lines.has(id) && this.first() !== id; }

  // Give slow automatic productions a small reserve at the opening only.
  // The renderer never waits for this clock. As soon as enough subsequent pictures
  // are available, or the deadline passes, the normal audio clock takes over.
  buffer(start, now) {
    const line = this.lines.get(start.line);
    if (!line || !start.following) return false;
    if (line.bufferUntil == null) {
      const interval = start.forecast.chunk;
      if (!(interval >= CHUNK * .8)) return false;
      line.bufferUntil = start.ready - start.lead + Math.min(12, start.following * 6);
      if (now >= line.bufferUntil) return false;
      line.buffering = true;
      this.onBuffer?.();
    }
    if (now < line.bufferUntil) {
      let needed = Math.min(2, start.following);
      for (const other of this.lines.values()) {
        if (other !== line && other.ready && --needed === 0) break;
      }
      if (needed > 0) return true;
    }
    if (line.buffering) {
      line.buffering = false;
      this.onBuffer?.();
    }
    return false;
  }

  // The avatar's stream was replaced: its lines get no more speech. Each ends with what is already on the clock (scheduled(id) seconds).
  leave(avatar, scheduled) {
    for (const [id, line] of this.lines) if (line.avatar === avatar) { line.seconds = scheduled(id); line.left = true; }
    this.advance();
  }

  duration(id, seconds) {
    const line = this.lines.get(id);
    if (!line || line.left) return;
    line.seconds = seconds;
    this.advance();
  }

  ended(id, duration) {
    const line = this.lines.get(id);
    if (!line) return;
    line.played += duration;
    this.advance();
  }

  advance() {
    while (this.lines.size) {
      const id = this.first(), line = this.lines.get(id);
      if (line.seconds == null || line.played + .001 < line.seconds) break;
      this.lines.delete(id);
      this.done?.(id, line.avatar);
    }
  }
}

export class AvatarPlayer {
  constructor(canvas, onFrame, order = null) {
    this.order = order;
    this.displayed = null;
    this.compressed = [];
    this.decodingCount = 0;
    this.epoch = 0;
    this.canvas = canvas;
    this.context2d = canvas.getContext('2d');
    this.onFrame = onFrame;
    this.frameTimes = new Map();  // arrival, decode and display timestamps
    this.speechEnds = [];
    this.onMargins = null;
    this.resetPacing();
    this.socket = null;
    this.stream = null;
    this.base = null;     // {clock, context}: the clock time of video time 0 for the current stretch, on the audio context (or the page's clock before one exists)
    this.pending = [];    // speech arriving before the first frame of its stretch
    this.starts = [];     // first live speech frames and their initial delay, in stream order
    this.rebuffer = null;
    this.liveLine = null; // a started live line: updated estimates only apply if it actually runs dry
    this.listening = null; // slow live runs: replay the spare while the new idle loop fills
    this.sources = new Set();  // {source, item, when, audible}: speech placed on the clock
    this.speaking = false;     // its speech is heard now (onSpeaking: the tile's speaking outline follows what is heard, not what the model makes)
    this.onSpeaking = null;
    this.voice = false;        // audio only: set before connect()
    this.onSource = null;      // onSource(source): a piece of its speech goes on the clock (its spectrum is drawn)
    this.onLine = null;        // onLine(line id): a line's first words are heard (the page shows its text from then on)
    this.lineAudio = new Map();  // line id -> Map(stream:time -> {when, duration}): its speech placed on the clock (a piece placed again replaces its entry)
    this.quiet = null;
    this.lead = LEAD;     // the playout delay of the next stretch (lead events)
    this.queue = [];      // {bitmap, time} decoded, drawn when the clock reaches them
    this.kept = [];       // {bitmap, time} of the last frames drawn (or passed over), the idle loop's
    this.loop = null;     // {frames, first, last, blink, after, at, left, move, progress, position, clock, until}: the idle loop, moves between video times
    this.fade = null;     // {canvas, left}: the loop's last picture, fading over the first new frames
    this.idles = []; // completed stretches waiting for their last picture to be drawn
    this.lookFrom = -Infinity; // first speech frame of the current look in this stream
    this.spare = null;    // {frames, first, last, blink, after}: the avatar's last idle loop (its own frames), replayed by pauses without one
    this.timer = null;
    this.decoding = Promise.resolve();
  }

  running() {
    // the clock of a stretch: the audio context once it plays (a page needs a click for it), else the page's
    return audio.context && (audio.paused || audio.resuming || audio.context.state === 'running') ? audio.context : null;
  }

  clock() {
    const context = this.running();
    return context ? context.currentTime : performance.now() / 1000;
  }

  connect(stream, presentFrom = 0) {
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
    this.lookFrom = -Infinity;
    if (this.interrupted) { this.fadeFrom(); this.interrupted = false; }
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const socket = new WebSocket(`${scheme}://${location.host}/gradio_api/wangp_stream_ws/${stream}?times=1${this.voice ? '&pictures=0' : ''}`);
    socket.binaryType = 'blob';
    let time = null;
    socket.onmessage = (event) => {
      if (typeof event.data === 'string') {
        time = JSON.parse(event.data).t;
        if (this.voice && time >= presentFrom - EPS) this.receive(NO_PICTURE, time);
        return;
      }
      // Theater stages the portrait on silence. Skip those JPEGs before decoding or starting
      // the playback clock. Speech and the retained listening loop keep their stream times.
      if (time == null || time >= presentFrom - EPS) this.receive(event.data, time);
    };
    this.socket = socket;
  }

  receive(blob, time) {
    if (time != null) {
      // Receipt counts even when decoding is capped behind an earlier line by
      // this same actor. Do not retain decoded frames for the whole reserve.
      if (this.order && this.starts.length) {
        const start = this.starts.find(s => !s.received && time >= s.from - EPS);
        if (start) {
          start.received = true;
          const line = this.order.lines.get(start.line);
          if (line) line.ready = true;
        }
      }
      this.frameTimes.set(Math.round(time * FPS), { received: performance.now() / 1000, backlog: this.compressed.length });
      if (this.frameTimes.size > FPS * 90) this.frameTimes.delete(this.frameTimes.keys().next().value);
    }
    this.compressed.push({ blob, time });
    this.decodeAhead();
  }

  decodeAhead() {
    // Keep at most a second of decoded pictures ahead. Queued speakers keep the rest as JPEGs.
    while (this.compressed.length && this.queue.length + this.decodingCount < FPS) {
      const { blob, time } = this.compressed.shift();
      this.decode(blob, time);
    }
  }

  decode(blob, time) {
    const epoch = this.epoch;
    this.decodingCount++;
    this.decoding = this.decoding.then(async () => {
      try {
        if (epoch !== this.epoch) return;
        const stats = time == null ? null : this.frameTimes.get(Math.round(time * FPS));
        if (stats) stats.decodeStart = performance.now() / 1000;
        const bitmap = blob === NO_PICTURE ? blob : await createImageBitmap(blob);
        if (epoch !== this.epoch) { bitmap.close(); return; }
        if (stats) stats.decoded = performance.now() / 1000;
        if (this.loop && time != null && time < this.loop.until) {  // a late frame of the looped stretch (none for a spare replayed)
          if (this.loop.reused) bitmap.close(); else this.loop.frames.push({ bitmap, time });
          return;
        }
        const first = this.starts.find(s => s.ready == null && time != null && time >= s.from - EPS);
        if (first) first.ready = (stats?.received ?? performance.now() / 1000) + first.lead;
        this.queue.push({ bitmap, time });
        if (time != null && (!this.starts.length || time < this.starts[0].from - EPS)
            && (this.base === null || this.base.context !== this.running())) this.start(time);
        const line = this.liveLine;
        if (line && this.rebuffer == null && time != null && this.pending.length && this.pending[0].t <= time + EPS
            && (!this.starts.length || time < this.starts[0].from - EPS)) {
          // A real underrun. Keep the next audio off the clock while later chunks
          // revise the forecast. One slow batch must not freeze the rest of the line.
          if (this.base.clock + time < this.clock()) this.rebuffer = time;
          else this.flushAudio();
        }
        this.run();
      } catch { /* a frame cut short */ }
      finally {
        if (epoch === this.epoch) {
          this.decodingCount--;
          this.decodeAhead();
        }
      }
    });
  }

  resetPacing() {
    // Per browser, character and stream. Replacing the list invalidates measurements
    // still in flight when settings change, even if the same stream stays open.
    this.margins = [];
  }

  bufferAdjustment(event) {
    const n = event.intervals;
    if (!n) return 0;
    // Prefer a recent similar length over an old exact match. Fade to zero
    // at a factor of two so long answers cannot dictate a short reply's wait.
    let best = 0, adjustment = 0;
    for (const [age, sample] of this.margins.entries()) {
      const ratio = n / sample.intervals;
      const weight = 2 * Math.min(ratio, 1 / ratio) - 1;
      const score = weight * .75 ** age;
      if (score <= best) continue;
      best = score;
      adjustment = sample.correction * ratio * weight;
    }
    // Keep the measured deficit and the projected remaining work.
    const trim = Math.min(event.lead * .25, Math.max(0, event.lead - (event.minimum ?? .1)));
    return Math.max(-trim, Math.min(1, adjustment));
  }

  setLead(event) {
    if (event.stream !== this.stream) return;
    if (event.revise != null) {
      if (this.liveLine?.from === event.revise) this.liveLine.lead = event.lead;
      const start = this.starts.find(s => s.from === event.revise);
      if (!start) return;
      // Revisions in either direction are relative to the same first decoded picture.
      // A late correction cannot move audio that has already been scheduled.
      start.forecast = event;
      start.adjustment = this.bufferAdjustment(event);
      const lead = event.lead + start.adjustment;
      if (start.ready != null) start.ready += lead - start.lead;
      start.lead = lead;
      return start.lead;
    }
    if (event.from != null) {
      this.listening = null;
      const adjustment = this.bufferAdjustment(event);
      this.starts.push({ line: event.line, from: event.from, lead: event.lead + adjustment, adjustment, forecast: event,
                         following: event.following_lines,
                         history: this.margins, ready: null, measure: event.measure, refreshLoop: event.refresh_loop });
    } else this.lead = event.lead;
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
    this.flushAudio();
  }

  flushAudio() {
    const pending = this.pending;
    this.pending = [];
    for (const item of pending) this.play(item);
  }

  run() {
    if (!this.timer) this.timer = setInterval(() => this.tick(), 500 / FPS);
  }

  draw(bitmap, time) {
    if (time != null) this.displayed = { stream: this.stream, time };
    if (bitmap === NO_PICTURE) { this.onFrame?.(); return; }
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
    if (frame.drawn != null && frame.time != null) {
      const stats = this.frameTimes.get(Math.round(frame.time * FPS));
      if (stats) {
        stats.drawn = frame.drawn / 1000;
        stats.audioTime = this.running()?.currentTime;
        stats.hidden = globalThis.document?.hidden;
      }
      if (this.speechEnds.length && frame.time >= this.speechEnds[0].to - 1.5 / FPS) this.reportMargins();
    }
    this.kept.push(frame);
    while (this.kept.length > KEPT) this.kept.shift().bitmap.close();
  }

  speechFinished(event) {
    if (event.stream !== this.stream) return;
    this.speechEnds.push(event);
    this.reportMargins(); // control and JPEG messages can arrive in either order
  }

  reportMargins() {
    const event = this.speechEnds[0];
    if (!event) return;
    const start = Math.round(event.from * FPS), end = Math.round(event.to * FPS);
    const first = this.frameTimes.get(start), last = this.frameTimes.get(end - 1);
    if (last?.drawn == null && !(this.displayed?.time >= event.to - EPS)) return;
    this.speechEnds.shift();
    if (first?.drawn == null || last?.drawn == null) return;
    // Measure against the original playback timeline. Rebasing after an underrun
    // must not turn a late frame into apparent spare time.
    // decodeAhead deliberately holds JPEGs when the playback clock falls behind.
    // Measure delivery independently, before the one-second decoded queue.
    let tightest = Infinity, arrival = Infinity, queueWait = 0, decode = 0, drawGap = 0;
    let previous = first.drawn, skipped = 0, backlog = 0, hidden = 0;
    for (let i = start; i < end; i++) {
      const frame = this.frameTimes.get(i);
      if (frame?.decoded == null) return;
      const due = first.drawn + (i - start) / FPS;
      tightest = Math.min(tightest, due - frame.decoded);
      arrival = Math.min(arrival, due - frame.received);
      if (frame.decodeStart != null) {
        queueWait = Math.max(queueWait, frame.decodeStart - frame.received);
        decode = Math.max(decode, frame.decoded - frame.decodeStart);
      }
      backlog = Math.max(backlog, frame.backlog || 0);
      if (frame.drawn == null) { skipped++; continue; }
      if (frame.hidden) hidden++;
      drawGap = Math.max(drawGap, frame.drawn - previous);
      previous = frame.drawn;
    }
    const elapsed = last.drawn - first.drawn;
    const clockLag = first.audioTime != null && last.audioTime != null ? elapsed - (last.audioTime - first.audioTime) : undefined;
    const line = this.liveLine;
    const intervals = Math.ceil((event.to - event.from) / CHUNK - 1e-6) - 1;
    if (intervals > 0 && line?.from === event.from && line.forecast.reserve != null && line.history === this.margins
        && Math.abs(first.drawn - line.first - line.committed) < .1) {
      // A reply ending earlier than estimated does not mean generation got faster.
      // Discount that surplus and most of the length reserve before learning a cut.
      const { intervals: predicted, chunk, reserve } = line.forecast;
      const shorter = Math.max(0, predicted - intervals) * Math.max(0, chunk - CHUNK);
      const target = Math.min(line.committed - line.adjustment, .35, .12 + .008 * intervals);
      const error = tightest <= target ? target - tightest : -Math.max(0, tightest - target - shorter - .75 * reserve);
      const correction = tightest < 0 ? Math.max(0, line.adjustment) + target - tightest
                                     : line.adjustment + .6 * error;
      this.margins.unshift({ intervals, correction: Math.max(-1.5, Math.min(1, correction)) });
      this.margins.length = Math.min(this.margins.length, 8);
    }
    this.onMargins?.(event, {
      seconds: event.seconds, wait: first.drawn - first.received, received: last.received,
      held: last.drawn - last.received, tightest, adjustment: line?.from === event.from ? line.adjustment : 0,
      trace: { arrival, queueWait, decode, drawGap, clockLag, overrun: elapsed - (end - start - 1) / FPS,
               frames: end - start, skipped, backlog, hidden },
    });
  }

  // The control and JPEG sockets can arrive in either order. Count only a video
  // frame actually drawn on the canvas, never a skipped frame or idle loop.
  whenDrawn(from, callback) {
    const report = drawn => {
      const received = this.frameTimes.get(Math.round(from * FPS))?.received;
      callback(drawn, received == null ? null : Math.max(0, drawn / 1000 - received));
    };
    const shown = this.kept.find(frame => frame.drawn != null && frame.time >= from - EPS);
    if (shown) report(shown.drawn);
    else this.awaitDraw = { from, callback: report };
  }

  whenSpoken(from, callback) {
    const start = this.liveLine?.from === from ? this.liveLine : this.starts.find(s => s.from === from);
    if (start?.line) this.awaitSpeech = { line: start.line, callback };
  }

  checkSpeech(now) {
    const watch = this.awaitSpeech;
    for (const entry of this.sources) {
      if (entry.item.line !== watch.line || entry.when > now) continue;
      entry.voiceAt ??= entry.when + speechOffset(entry.source.buffer);
      if (entry.voiceAt <= now) {
        watch.at = entry.voiceAt;
        break;
      }
    }
    if (watch.at == null) return;
    const stamp = audio.context.getOutputTimestamp?.();
    const clock = stamp?.performanceTime > 0 ? stamp : { contextTime: now, performanceTime: performance.now() };
    if (clock.contextTime < watch.at) return;
    this.awaitSpeech = null;
    watch.callback(clock.performanceTime - (clock.contextTime - watch.at) * 1000);
  }

  tick() {
    if (audio.paused || audio.resuming) return;
    this.decodeAhead();
    const now = this.clock();
    if (this.awaitSpeech) this.checkSpeech(now);
    for (const entry of this.sources) {
      if (!entry.audible && entry.when <= now) {
        entry.audible = true;
        this.audible();
        if (entry.item.line) this.onLine?.(entry.item.line);
      }
    }
    const queue = this.queue;
    if (this.rebuffer != null) {
      const t = this.rebuffer, line = this.liveLine;
      const delay = line.first + line.lead + t - line.from - performance.now() / 1000;
      if (delay > .1) return;
      this.rebuffer = null;
      this.start(t, Math.max(.04, delay));
    }
    const idle = this.listening;
    if (idle && this.spare && !this.starts.length && this.base && now >= this.base.clock + idle.from
        && (!queue.length || queue[0].time >= idle.from - EPS)) {
      // Do not play half-second bursts of silence with a gap between them. The
      // previous listening loop covers generation, then idle() takes the new one.
      if (!this.loop) this.replay({ to: idle.from });
      while (queue.length && queue[0].time < idle.to - EPS) this.keep(queue.shift());
      this.finishIdles();
    }
    // A faster render can finish a whole listening loop before the next line.
    // Keep every loop frame for pauses, but don't play through the loop just to
    // reach queued speech. The preceding mouth-settling frames still play.
    const tail = this.idles[0]?.event, next = this.starts[0];
    if (tail?.loop && next?.received && this.liveLine && this.liveLine.from < tail.from
        && Math.abs(tail.to - next.from) < EPS && this.order?.first() === next.line) {
      while (queue.length && queue[0].time >= tail.from - EPS && queue[0].time < tail.to - EPS) {
        this.keep(queue.shift());
      }
      // The decoder keeps only one second ahead. Wait for the complete loop
      // even if its control event arrived several lines ago.
      if (this.kept.at(-1)?.time >= tail.to - 1.5 / FPS) this.finishIdles();
    }
    // Warmup frames can already have started the stream clock. Keep the line's audio pending until its
    // own frames arrive. Credit time already buffered behind earlier frames and preserve continuous playback.
    while (this.starts.length && queue.length && queue[0].time >= this.starts[0].from - EPS) {
      const start = this.starts[0];
      if (this.order?.blocked(start.line)) break;
      const due = this.base?.context === this.running() ? this.base.clock + queue[0].time : now;
      if (start.ready == null) start.ready = performance.now() / 1000 + start.lead;
      const delay = start.ready - performance.now() / 1000;
      if (delay > 0.1) break;  // leave the line adjustable until audio scheduling time
      // Fixed streaming can take over two seconds to produce its first joint pass.
      // When the second audio packet exists, measure that burst before committing.
      if (start.measure && queue.at(-1).time < start.from + CHUNK - EPS
          && this.pending.some(a => a.t >= start.from + CHUNK - EPS && a.line === start.line)) break;
      if (start.following && this.order?.buffer(start, performance.now() / 1000)) break;
      this.starts.shift();
      this.liveLine = { ...start, first: start.ready - start.lead, committed: start.lead };
      this.start(queue[0].time, Math.max(0, due - now, delay));
    }

    if (queue.length && (queue[0].time == null || this.base !== null && now >= this.base.clock + queue[0].time
        && (!this.starts.length || queue[0].time < this.starts[0].from - EPS))) {
      let index = 0;  // the newest frame due: those before it are passed over (a page that was hidden)
      while (index + 1 < queue.length && queue[index + 1].time != null && now >= this.base.clock + queue[index + 1].time
             && (!this.starts.length || queue[index + 1].time < this.starts[0].from - EPS)) index++;
      queue.splice(0, index).forEach(frame => this.keep(frame));
      const frame = queue.shift();
      // The next line already has its own start. Do not charge its buffer again to a late listening frame.
      if (!this.starts.length && frame.time != null && now - (this.base.clock + frame.time) > LATE) this.start(frame.time);
      if (this.loop) this.endLoop();
      // A new outfit can be several queued speakers away. Retire the old loop
      // only at the first displayed frame of that line, after endLoop saved it.
      if (this.liveLine?.refreshLoop && frame.time >= this.liveLine.from - EPS) {
        this.lookFrom = this.liveLine.from;
        this.liveLine.refreshLoop = false;
        this.listening = null;
        this.dropSpare();
      }
      this.draw(frame.bitmap, frame.time);
      frame.drawn = performance.now();
      if (this.awaitDraw && frame.time != null && frame.time >= this.awaitDraw.from - EPS) {
        const { callback } = this.awaitDraw;
        this.awaitDraw = null;
        callback(frame.drawn);
      }
      this.keep(frame);
      this.finishIdles();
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
      if (position !== loop.position) { loop.position = position; this.draw(frames[position].bitmap, frames[position].time); }
      return;
    }
    if (this.idles.length) this.finishIdles();  // timeout for a missing final picture
    if (!queue.length && !this.listening && !this.loop && !this.idles.length) { clearInterval(this.timer); this.timer = null; }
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

  dropSpare() {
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
    // Enter at a different point in the final open-eyed stretch. Keep the
    // bitmap, the clock and the playback cursor on the same recorded frame.
    const [from, to] = this.loop.move;
    const start = from + (to - from) * Math.random() * .8;
    while (this.loop.position > 0 && spare.frames[this.loop.position - 1].time >= start) this.loop.position--;
    const frame = spare.frames[this.loop.position];
    this.loop.progress = (from - frame.time) / (from - to);
    this.draw(frame.bitmap, frame.time);
    this.run();
  }

  captureSpare(event) {
    // the listening frames of the avatar's warmup (once drawn): its spare until a pause makes a loop of its own (copies: drawn frames go)
    const stale = () => event.stream !== this.stream || this.spare || event.to <= this.lookFrom + EPS;
    if (stale()) return;
    let tries = 0;
    const check = async () => {
      if (stale()) return;
      if (!(this.kept.length && this.kept.at(-1).time >= event.to - 1.5 / FPS) && ++tries <= 100) { setTimeout(check, 50); return; }
      const frames = this.kept.filter(frame => frame.time != null && frame.time >= event.from - 1e-3 && frame.time < event.to);
      if (frames.length < 6) return;
      const copies = (await Promise.all(frames.map(frame => createImageBitmap(frame.bitmap).then(bitmap => ({ bitmap, time: frame.time }), () => null)))).filter(Boolean);
      if (stale() || copies.length < 6) { copies.forEach(frame => frame.bitmap.close()); return; }
      this.spare = { frames: copies, first: copies[0].time, last: copies.at(-1).time };
    };
    check();
  }

  listen(event) {
    if (event.stream !== this.stream || !this.spare) return;
    this.listening = event;
    this.run();
  }

  idle(event) {
    if (event.stream !== this.stream) return;
    // Control messages can precede playback by several lines. Take the loop
    // on its last picture, before the next line can displace it from kept.
    this.idles.push({ event, deadline: performance.now() + 5000 });
    this.finishIdles();
    if (this.idles.length) this.run();
  }

  finishIdles() {
    while (this.idles.length) {
      const { event, deadline } = this.idles[0];
      if (event.to <= this.lookFrom + EPS) { this.idles.shift(); continue; }
      const last = this.kept.at(-1)?.time;
      // The next line can already be waiting for another speaker. Only
      // pictures belonging to this stretch should prevent it from looping.
      if (this.queue.length && this.queue[0].time < event.to - EPS) break;
      if (!(last >= event.to - 1.5 / FPS) && performance.now() < deadline) break;
      this.idles.shift();
      if (this.loop && !this.listening || this.liveLine?.from >= event.to - EPS) continue;
      this.listening = null;
      const frames = event.loop === false ? [] : this.kept.filter(frame => frame.time != null && frame.time >= event.from - 1e-3 && frame.time < event.to);
      this.base = null;  // the stream's clock stops: the next frames start a new stretch
      if (frames.length < 6) {
        if (!this.loop && event.animate !== false && this.spare) this.replay(event);
        continue;
      }
      if (this.loop) this.endLoop();
      const first = frames[0].time, lastTime = frames.at(-1).time;
      let [blink, after] = event.blink || [];
      if (!(blink > first && after < lastTime)) blink = after = undefined;
      this.loop = { frames, first, last: lastTime, blink, after, at: lastTime, left: PASSES[Math.floor(Math.random() * PASSES.length)] - 1, progress: 0, position: frames.length - 1, clock: this.clock(), until: event.to };
      this.loop.move = this.nextMove(this.loop);
      this.kept = this.kept.filter(frame => !frames.includes(frame));  // the loop owns them now
      this.run();
    }
  }

  play(item) {
    if (item.stream !== this.stream) return;
    audioContext();
    if (this.rebuffer != null || this.starts.length && item.t >= this.starts[0].from - EPS) { this.pending.push(item); return; }
    // Audio arrives at the model's read, potentially long before the corresponding
    // pictures. Schedule only decoded chunks so an unexpected stall cannot cut words.
    if (this.liveLine && item.t > (this.queue.at(-1)?.time ?? this.kept.at(-1)?.time ?? -Infinity) + EPS) {
      this.pending.push(item);
      return;
    }
    if (this.base === null || this.base.context === null || this.base.context !== this.running()) { this.pending.push(item); return; }  // placed again by its next frame
    const context = audio.context;
    const bytes = Uint8Array.from(atob(item.pcm), c => c.charCodeAt(0));
    const samples = new Int16Array(bytes.buffer, 0, bytes.length >> 1);
    const buffer = context.createBuffer(1, samples.length, item.rate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(audio.output || context.destination);
    this.onSource?.(source);
    // A delayed packet must never count as heard before a sample actually plays.
    // Carry a real underrun forward on both clocks and preserve the whole packet.
    const late = context.currentTime - (this.base.clock + item.t);
    if (late > 0) this.base.clock += late + .01;
    const when = this.base.clock + item.t;
    if (item.line) {
      if (!this.lineAudio.has(item.line)) this.lineAudio.set(item.line, new Map());
      this.lineAudio.get(item.line).set(`${item.stream}:${item.t}`, { when, duration: buffer.duration });
    }
    source.start(when);
    const entry = { source, item, when, audible: false };
    this.sources.add(entry);
    source.onended = () => {
      if (!this.sources.delete(entry)) return; // stopped or placed again on a different clock
      this.order?.ended(item.line, buffer.duration);
      this.audible();
    };
  }

  linePlayed(line) {
    // Scheduled audio only, clipped to the samples that reached the output clock.
    const pieces = this.lineAudio.get(line);
    if (!pieces || !audio.context) return 0;
    // Web Audio renders a few samples ahead of the output device.
    const now = audio.context.getOutputTimestamp?.().contextTime ?? audio.context.currentTime;
    let played = 0;
    for (const { when, duration } of pieces.values()) played += Math.min(duration, Math.max(0, now - when));
    return played;
  }

  lineScheduled(line) {
    return [...this.lineAudio.get(line)?.values() ?? []].reduce((sum, { duration }) => sum + duration, 0);
  }

  forgetLine(line) {
    this.lineAudio.delete(line);
    if (this.awaitSpeech?.line === line && this.awaitSpeech.at == null) this.awaitSpeech = null;
  }

  audible() {  // whether its speech is heard now; a gap shorter than 0.3 s (the joint between two pieces) keeps it speaking
    const now = [...this.sources].some(entry => entry.audible);
    clearTimeout(this.quiet);
    if (now && !this.speaking) { this.speaking = true; this.onSpeaking?.(true); }
    else if (!now && this.speaking) this.quiet = setTimeout(() => { this.speaking = false; this.onSpeaking?.(false); }, 300);
  }

  silence() {
    this.speechEnds.length = 0;
    this.rebuffer = null;
    this.liveLine = null;
    this.listening = null;
    this.awaitDraw = null;
    this.awaitSpeech = null;
    this.sources.forEach(entry => { try { entry.source.stop(); } catch { /* ended */ } });
    this.sources.clear();
    this.pending = [];
    this.starts = [];
    this.audible();
  }

  discard() {
    this.interrupted = Boolean(this.displayed);
    this.silence();
    this.close();
    this.dropSpare();
    this.lineAudio.clear();
  }

  close() {
    this.epoch++;
    this.idles.length = 0;
    this.compressed = [];
    this.decodingCount = 0;
    this.decoding = Promise.resolve();
    this.displayed = null;
    this.resetPacing();
    this.speechEnds.length = 0;
    this.frameTimes.clear();
    this.rebuffer = null;
    this.liveLine = null;
    this.listening = null;
    this.awaitDraw = null;
    this.awaitSpeech = null;
    if (this.socket) { this.socket.onmessage = null; try { this.socket.close(); } catch { /* closed */ } }
    this.socket = null;
    this.stream = null;
    this.base = null;
    this.lead = LEAD;
    this.pending = [];
    this.starts = [];
    clearTimeout(this.quiet);
    if (this.speaking) { this.speaking = false; this.onSpeaking?.(false); }
    clearInterval(this.timer);
    this.timer = null;
    if (this.loop && this.loop.frames !== this.spare?.frames) this.loop.frames.forEach(frame => frame.bitmap.close());
    this.loop = null;
    this.fade = null;
    [...this.kept, ...this.queue].forEach(frame => frame.bitmap.close());
    this.kept = [];
    this.queue = [];
  }
}
