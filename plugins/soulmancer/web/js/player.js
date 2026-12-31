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
const MIN_PAUSE = 9;  // leave at least five pictures after trimming the edges of a speech pause
const CHUNK = 12 / FPS;
const STALLED_MS = 5000;  // no progress on this stretch, measured from the last picture
const LEAD = CHUNK;   // the playout delay before the engine's first estimate: one chunk of the model
const LATE = 0.3;   // a frame due this long ago starts a new stretch (the model stalled), the delay waited again: its speech waits for it
const FADE = 6;     // frames over which new frames cross-fade from the idle loop
const PASSES = [3, 3, 3, 3, 5, 5, 5, 7, 7, 9];  // passes over a stretch without a blink before the loop crosses the blink: mostly 3

const NO_PICTURE = { close() {} };  // audio only: the stream's times keep the clock, nothing is drawn
const EPS = 0.25 / FPS;  // (video times compared across frames, speech and events)
const ZOOM_SECONDS = 12 / FPS;

// Find the close portrait inside the wide picture once per camera change. Use a small
// colour template of the head and shoulders so the same search works for a robot or pet.
// Measure and draw both distances in the close-up's coordinates. The body
// stream can be much narrower, so its sides move into view as we pull back.
function fitFrame(ctx, frame, w, h, aspect = w / h, scale = 1, x = 0, y = 0) {
  const ratio = frame.width / frame.height / aspect;
  const width = Math.min(1, ratio), height = Math.min(1, 1 / ratio);
  ctx.drawImage(frame, ((1 - width) / 2 - x) * w / scale, ((1 - height) / 2 - y) * h / scale,
                width * w / scale, height * h / scale);
}

function portraitCrop(close, wide) {
  const w = 88, h = 120, sample = document.createElement('canvas');
  sample.width = w;
  sample.height = h;
  const context = sample.getContext('2d', { willReadFrequently: true });
  const pixels = frame => {
    if (frame === wide) context.clearRect(0, 0, w, h);
    fitFrame(context, frame, w, h, close.width / close.height);
    return context.getImageData(0, 0, w, h).data;
  };
  const a = pixels(close), b = pixels(wide);
  let best = Infinity, crop;
  // The face is usually central in the portrait, but can move down when seated.
  // Penalize unlikely matches in the scenery. Refine only around the best coarse match.
  function search(left, right, top, bottom, small, large, step) {
    for (let size = small; size <= large; size += step) {
      const scale = size / w;
      const xs = [], ys = [];
      for (let x = -24; x <= 24; x += 4) xs.push(Math.round(x * scale));
      for (let y = -36; y <= 44; y += 5) ys.push(Math.round(y * scale) * w);
      for (let cy = top; cy <= bottom; cy += step) {
        if (cy < 48 * scale || cy + 72 * scale > h) continue;
        for (let cx = left; cx <= right; cx += step) {
          if (cx < size / 2 || cx + size / 2 > w) continue;
          let score = 9 * (cx - 44) ** 2 + 3 * (cy - 28) ** 2 + 2 * (size - 27) ** 2;
          for (let j = 0; j < ys.length && score < best; j++) {
            let i = ((12 + j * 5) * w + 20) * 4;
            const offset = cy * w + cx + ys[j];
            for (const x of xs) {
              const k = (offset + x) * 4;
              score += Math.abs(a[i] - b[k]) + Math.abs(a[i+1] - b[k+1]) + Math.abs(a[i+2] - b[k+2]);
              i += 16;
            }
          }
          if (score < best) {
            best = score;
            crop = { scale, x: (cx - size / 2) / w, y: (cy - 48 * scale) / h, cx, cy, size };
          }
        }
      }
    }
  }
  search(23, 65, 12, 66, 15, 60, 3);
  const { cx, cy, size } = crop;
  search(cx-2, cx+2, cy-2, cy+2, size-2, size+2, 1);
  return crop;
}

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

// Compare the margins and clothing separately. A new jacket can leave most of the picture unchanged.
// The samples are tiny CPU buffers. Only scan them at the cut, never read pixels back from the canvas.
function difference(a, b, checkLook = false) {
  let total = 0, left = 0, right = 0;
  for (let y = 0; y < 16; y += 4) {
    let band = 0;
    for (let i = y * 48; i < (y + 4) * 48; i++) {
      const delta = Math.abs(a[i] - b[i]);
      band += delta;
      if (i % 48 < 9) left += delta;
      if (i % 48 >= 39) right += delta;
    }
    if (checkLook && band > 30 * 4 * 48) return Infinity;
    total += band;
  }
  if (checkLook && Math.max(left, right) > 30 * 16 * 9) return Infinity;
  return total / a.length;
}

function listeningClip(kept, spare, lookFrom, time, pause) {
  const shown = kept.findLastIndex(frame => frame.time === time);
  const current = kept[shown];
  if (!current?.sample) return null;
  let best = null;
  function search(source, speech) {
    let end = source === kept ? shown + 1 : source.length;
    for (let i = end - 1; i >= 0; --i) {
      const frame = source[i];
      if (!frame.sample || (speech && frame.time < lookFrom - EPS)) break;
      const distance = difference(current.sample, frame.sample, true);
      if (distance > 20) break; // don't search back across a change of scene
      if (speech && !frame.quiet) { end = i; continue; }
      if (i + 1 < end && (source[i+1].time - frame.time > 1.5 / FPS || difference(frame.sample, source[i+1].sample) > 8)) end = i + 1;
      if (end - i < (speech ? MIN_PAUSE : 6)) continue;
      // Vidu can start opening the mouth a few frames ahead of the next voiced sound.
      const first = speech ? i + 1 : i, last = speech ? end - 3 : end;
      // Favour a full second over an obvious rapid repeat. Break ties in favour of newer material.
      const score = difference(current.sample, source[first].sample) + (speech ? (current.time - source[last-1].time) * 2 : 3)
                    + Math.max(0, FPS - (last - first)) * .4;
      if (!best || score < best.score) best = { source, first, last, score };
    }
  }
  search(kept, true);
  if (pause.length) search(pause, true);
  if (spare) search(spare.frames, false);
  return best;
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
    this.samples = new Map(); // stream frame number -> CPU colour grid and speech pause
    this.pauseFrames = []; // one recent speech pause when a new look has no idle loop yet
    this.cut = null;      // borrowed during a microphone check, owned after an interruption
    this.loop = null;     // {frames, first, last, blink, after, at, left, move, progress, position, clock, until}: the idle loop, moves between video times
    this.fade = null;     // {canvas, left, length}: the loop's last picture, fading over the first new frames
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

  connect(stream, presentFrom = 0, zoom = null, setupIdle = false) {
    if (this.stream === stream) return;
    // a new run of the avatar (its task given back to the queue for another generation, then started again): its idle loop goes on until
    // the new stream's first frames, which cross-fade from it
    const loop = this.loop;
    this.loop = null;
    this.close(true);
    if (loop) {
      this.loop = { ...loop, until: -Infinity };
      this.run();
    }
    this.stream = stream;
    if (setupIdle) this.setupIdle = { frames: [], until: presentFrom };
    this.lookFrom = -Infinity;
    if (this.interrupted && !this.cut) this.fadeFrom();
    this.interrupted = false;
    if (this.cut) this.run();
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
      else if (zoom && Math.abs(time - presentFrom + 1/FPS) < EPS && this.canvas.width &&
               !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        // The last hidden setup frame is already in the stream. It must never enter
        // the audio queue, line cursor, idle samples or recorded speech.
        this.prepareZoom(event.data, zoom);
      } else if (this.setupIdle && time >= presentFrom - CHUNK - EPS) {
        this.keepSetup(event.data, time);
      }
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

  // A voice-only timestamp can beat its lead message on the other socket. Give it
  // the normal speech margin, since there is no video chunk to wait for.
  start(time, ahead = this.voice ? .1 : this.lead) {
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

  async prepareZoom(blob, direction) {
    const epoch = this.epoch;
    let target;
    try {
      target = await createImageBitmap(blob);
      if (this.epoch !== epoch || this.kept.length || this.cut?.pending || !this.canvas.width) return;
      const source = document.createElement('canvas');
      source.width = this.canvas.width;
      source.height = this.canvas.height;
      source.getContext('2d').drawImage(this.canvas, 0, 0);
      const out = direction === 'out';
      const crop = out ? portraitCrop(source, target) : portraitCrop(target, source);
      // Retire the outgoing loop only once the destination has decoded successfully.
      if (this.cut) this.endCut();
      if (this.loop) this.endLoop(false);
      this.dropSpare();
      this.fade = this.displayed = null;
      this.zoom = { source, target, out, crop, context: this.running(), start: this.clock(), frame: -1 };
      target = null;
      this.run();
    } catch { /* Missing setup or unreadable canvas: use the normal stream handoff. */ }
    finally { target?.close(); }
  }

  drawZoom(bitmap = null) {
    const z = this.zoom;
    if (bitmap) z.live = true;
    else if (z.live) return;  // once pictures are playing, only advance with them
    const now = this.clock(), context = this.running();
    if (context !== z.context) {
      // The first user gesture can replace the page clock with an unrelated audio clock.
      z.start = now - Math.max(0, z.frame) / FPS;
      z.context = context;
    }
    const t = Math.min(1, Math.max(0, (now - z.start) / ZOOM_SECONDS));
    const frame = Math.floor(t * ZOOM_SECONDS * FPS);
    if (!bitmap && frame === z.frame) return;
    z.frame = frame;
    const incoming = bitmap || z.target;
    const wide = z.out ? incoming : z.source, close = z.out ? z.source : incoming;
    const { width, height } = close;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    const p = z.out ? t : 1 - t;
    const scale = z.crop.scale ** (1 - p*p*(3 - 2*p));
    const offset = (1 - scale) / (1 - z.crop.scale);
    const ctx = this.context2d;
    if (wide.width * height !== wide.height * width) ctx.clearRect(0, 0, width, height);
    fitFrame(ctx, wide, width, height, width / height, scale, z.crop.x*offset, z.crop.y*offset);
    // Exchange the two live pictures only at the close end, where their sizes match.
    if (p < .2) {
      const q = p / .2;
      ctx.globalAlpha = 1 - q*q*(3 - 2*q);
      ctx.drawImage(close, 0, 0, width, height);
      ctx.globalAlpha = 1;
    }
    if (t >= 1) this.endZoom();
  }

  endZoom() {
    this.zoom?.target.close();
    this.zoom = null;
  }

  draw(bitmap, time) {
    if (time != null) this.displayed = { stream: this.stream, time };
    if (bitmap === NO_PICTURE) { this.onFrame?.(); return; }
    const { canvas } = this;
    if (this.zoom) this.drawZoom(bitmap);
    else {
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) { canvas.width = bitmap.width; canvas.height = bitmap.height; }
      this.context2d.drawImage(bitmap, 0, 0);
    }
    if (this.fade) {
      this.context2d.globalAlpha = this.fade.left / (this.fade.length + 1);
      fitFrame(this.context2d, this.fade.canvas, canvas.width, canvas.height);
      this.context2d.globalAlpha = 1;
      if (--this.fade.left <= 0) this.fade = null;
    }
    this.onFrame?.();
  }

  listeningSamples(event) {
    if (event.stream !== this.stream) return;
    for (const [index, quiet, rgb] of event.frames) {
      this.samples.set(index, { quiet, rgb });
      if (this.samples.size > FPS * 90) this.samples.delete(this.samples.keys().next().value);
    }
  }

  sampleFrame(frame) {
    const index = Math.round(frame.time * FPS);
    const sample = this.samples.get(index);
    if (sample) {
      this.samples.delete(index);
      frame.quiet = sample.quiet;
      const rgb = atob(sample.rgb);
      frame.sample = new Uint8Array(rgb.length);
      for (let i = 0; i < rgb.length; i++) frame.sample[i] = rgb.charCodeAt(i);
    }
  }

  async keepSetup(blob, time) {
    // At most one silent chunk. Never enqueue it as speech or as visible stream frames.
    const idle = this.setupIdle;
    if (idle.frames.length >= CHUNK * FPS) return;
    const frame = { time };
    idle.frames.push(frame);
    try {
      const bitmap = await createImageBitmap(blob);
      if (idle !== this.setupIdle) bitmap.close();
      else frame.bitmap = bitmap;
    } catch { /* Skip this candidate. */ }
  }

  dropSetup() {
    this.setupIdle?.frames.forEach(frame => frame.bitmap?.close());
    this.setupIdle = null;
  }

  keep(frame) {
    const idle = this.idles[0];
    if (idle && frame.time != null && frame.time < idle.event.to) idle.deadline = performance.now() + STALLED_MS;
    this.sampleFrame(frame);
    if (this.setupIdle && (this.lookFrom > this.setupIdle.until + EPS || frame.time > this.setupIdle.until + 8)) this.dropSetup();
    if (frame.drawn != null && frame.time != null) {
      const stats = this.frameTimes.get(Math.round(frame.time * FPS));
      if (stats) {
        stats.drawn = frame.drawn / 1000;
        stats.audioTime = this.running()?.currentTime;
        stats.hidden = globalThis.document?.hidden;
      }
      if (this.speechEnds.length) {
        this.speechEnds[0].deadline = frame.drawn + STALLED_MS;
        if (frame.time >= this.speechEnds[0].to - 1.5 / FPS) this.reportMargins();
      }
    }
    this.kept.push(frame);
    if (this.pauseFrames.length && frame.time - this.pauseFrames.at(-1).time > 8) this.forgetPause();
    if (this.kept.length > KEPT) {
      // The microphone may confirm speech just as a pause rolls out of kept. Save only
      // material that would otherwise be evicted, never copy or decode another picture.
      const frames = this.kept;
      let n = 0;
      if (!this.spare && frames[0].time >= this.lookFrom - EPS) {
        while (n < 20 && frames[n].quiet && (!n || frames[n].time - frames[n-1].time < 1.5 / FPS)) n++;
      }
      if (n >= MIN_PAUSE) {
        this.forgetPause();
        this.pauseFrames = frames.splice(0, n);
      } else frames.shift().bitmap.close();
    }
  }

  forgetPause() {
    this.pauseFrames.forEach(frame => frame.bitmap.close());
    this.pauseFrames = [];
  }

  speechFinished(event, timing) {
    if (event.stream !== this.stream) return;
    this.speechEnds.push({ ...event, timing, deadline: performance.now() + STALLED_MS });
    this.reportMargins(); // control and JPEG messages can arrive in either order
    if (this.speechEnds.length) this.run();
  }

  reportMargins(force = false) {
    while (this.speechEnds.length) {
      const event = this.speechEnds[0];
      const last = this.frameTimes.get(Math.round(event.to * FPS) - 1);
      if (!force && last?.drawn == null && !(this.displayed?.time >= event.to - EPS)) break;
      this.speechEnds.shift();
      this.measurePlayback(event);
    }
  }

  measurePlayback(event) {
    const start = Math.round(event.from * FPS), end = Math.round(event.to * FPS);
    const first = this.frameTimes.get(start), last = this.frameTimes.get(end - 1);
    // Measure against the original playback timeline. Rebasing after an underrun
    // must not turn a late frame into apparent spare time.
    // decodeAhead deliberately holds JPEGs when the playback clock falls behind.
    // Measure delivery independently, before the one-second decoded queue.
    let tightest, arrival, queueWait, decode, drawGap;
    let received = 0, decoded = 0, drawn = 0, backlog = 0, hidden = 0;
    let firstShown, lastShown;
    for (let i = start; i < end; i++) {
      const frame = this.frameTimes.get(i);
      if (!frame) continue;
      received++;
      backlog = Math.max(backlog, frame.backlog);
      if (frame.decodeStart != null) {
        queueWait = Math.max(queueWait ?? 0, frame.decodeStart - frame.received);
        if (frame.decoded != null) decode = Math.max(decode ?? 0, frame.decoded - frame.decodeStart);
      }
      if (frame.decoded != null) decoded++;
      // Without the opening draw there is no measured origin for these deadlines.
      if (first?.drawn != null) {
        const due = first.drawn + (i - start) / FPS;
        arrival = Math.min(arrival ?? Infinity, due - frame.received);
        if (frame.decoded != null) tightest = Math.min(tightest ?? Infinity, due - frame.decoded);
      }
      if (frame.drawn == null) continue;
      drawn++;
      if (frame.hidden) hidden++;
      firstShown ??= frame;
      if (lastShown) drawGap = Math.max(drawGap ?? 0, frame.drawn - lastShown.drawn);
      lastShown = frame;
    }
    const clockLag = drawn > 1 && firstShown.audioTime != null && lastShown.audioTime != null
      ? lastShown.drawn - firstShown.drawn - (lastShown.audioTime - firstShown.audioTime) : undefined;
    const frames = end - start;
    const inLine = t => t >= event.from - EPS && t < event.to - EPS;
    const queued = this.queue.filter(frame => inLine(frame.time)).length;
    const belongs = item => item.stream === event.stream && inLine(item.t);
    const pendingAudio = this.pending.filter(belongs).length;
    const playingAudio = [...this.sources].filter(entry => belongs(entry.item)).length;
    const partial = first?.drawn == null || last?.drawn == null || decoded !== frames || pendingAudio > 0;
    const line = this.liveLine;
    const intervals = Math.ceil((event.to - event.from) / CHUNK - 1e-6) - 1;
    if (!partial && intervals > 0 && line?.from === event.from && line.forecast.reserve != null && line.history === this.margins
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
      seconds: event.seconds, wait: first?.drawn == null ? undefined : first.drawn - first.received, received: last?.received,
      held: last?.drawn == null ? undefined : last.drawn - last.received, tightest, adjustment: line?.from === event.from ? line.adjustment : 0,
      trace: { arrival, queueWait, decode, drawGap, clockLag,
               overrun: first?.drawn == null || last?.drawn == null ? undefined : last.drawn - first.drawn - (frames - 1) / FPS,
               partial, frames, received, decoded, drawn, queued, skipped: decoded - drawn - queued, backlog, hidden, pendingAudio, playingAudio },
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
    const end = this.speechEnds[0];
    if (this.cut?.pending || audio.paused || audio.resuming) {
      if (end) end.deadline = performance.now() + STALLED_MS;
      if (this.cut?.pending) this.drawCut();
      return;
    }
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
        && (queue.length ? queue[0].time >= idle.from - EPS : this.kept.at(-1)?.time >= idle.from - 1.5 / FPS)
        && !this.pending.some(item => item.t < idle.from - EPS)) {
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
      if (this.cut) this.endCut();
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
    // A missing final picture may never trigger keep(). Give queued speakers
    // and deliberate startup buffering their full wait before measuring a stall.
    if (end && performance.now() >= end.deadline) {
      if (this.order?.blocked(end.line) || this.order?.lines.get(end.line)?.buffering
          || this.starts.some(s => s.from === end.from && s.ready * 1000 > performance.now())) {
        end.deadline = performance.now() + STALLED_MS;
      } else {
        this.speechEnds.shift();
        this.measurePlayback(end);
      }
    }
    if (this.zoom) { this.drawZoom(); return; }
    if (this.cut) { this.drawCut(); return; }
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
    if (!queue.length && !this.listening && !this.loop && !this.idles.length && !this.speechEnds.length) { clearInterval(this.timer); this.timer = null; }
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

  fadeFrom(length = FADE) {
    // the next frames cross-fade from the picture shown now (a copy)
    if (!this.canvas.width) return;
    const copy = document.createElement('canvas');
    copy.width = this.canvas.width;
    copy.height = this.canvas.height;
    copy.getContext('2d').drawImage(this.canvas, 0, 0);
    this.fade = { canvas: copy, left: length, length };
  }

  endLoop(fade = true) {
    // the new frames cross-fade from the loop's last picture; the loop's frames become the spare (a replayed spare stays one)
    if (fade) this.fadeFrom();
    const loop = this.loop;
    this.loop = null;
    if (!loop.reused) this.setSpare(loop);
  }

  setSpare(loop) {
    this.forgetPause();
    const old = this.spare;
    this.spare = { frames: loop.frames, first: loop.first, last: loop.last, blink: loop.blink, after: loop.after };
    if (old && old.frames !== loop.frames) old.frames.forEach(frame => frame.bitmap.close());
  }

  dropSpare() {
    this.forgetPause();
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
      const copies = (await Promise.all(frames.map(frame => createImageBitmap(frame.bitmap).then(bitmap => ({ bitmap, time: frame.time, sample: frame.sample }), () => null)))).filter(Boolean);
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
    this.idles.push({ event, deadline: performance.now() + STALLED_MS });
    this.finishIdles();
    if (this.idles.length) this.run();
  }

  finishIdles() {
    if (this.cut?.pending) return; // the microphone check still borrows these frames
    while (this.idles.length) {
      const { event, deadline } = this.idles[0];
      if (event.to <= this.lookFrom + EPS) { this.idles.shift(); continue; }
      const last = this.kept.at(-1)?.time;
      // The next line can already be waiting for another speaker. Only
      // pictures belonging to this stretch should prevent it from looping.
      if (this.queue.length && this.queue[0].time < event.to - EPS) break;
      // The decoded queue can be empty between JPEGs. Never let a listening
      // loop consume the pictures that would release an earlier speech packet.
      if (this.pending.some(item => item.t < event.to - EPS)) break;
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
      this.dropSetup();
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
    this.reportMargins(true);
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

  previewCut() {
    if (this.voice || this.cut || !this.displayed) return;
    const loop = this.loop;
    let clip = loop ? { source: loop.frames, first: 0, last: loop.frames.length }
                      : listeningClip(this.kept, this.spare, this.lookFrom, this.displayed.time, this.pauseFrames);
    if (!clip && this.setupIdle) {
      // Check the actual colors at the cut. The first line can already have changed the scene.
      for (const frame of this.setupIdle.frames) if (frame.bitmap && !frame.sample) this.sampleFrame(frame);
      clip = listeningClip(this.kept, this.setupIdle, this.lookFrom, this.displayed.time, []);
    }
    if (!clip) return;
    const { source, first, last } = clip;
    // Slow short pauses down so a pass out and back takes at least a second.
    const fps = Math.min(FPS, (last - first - 1) * 2);
    this.fadeFrom(Math.round(FADE * fps / FPS));
    this.cut = { source, first, frames: source.slice(first, last), pending: true, start: performance.now(), fps,
                 position: -1, offset: loop?.position ?? 0 };
    this.run();
  }

  drawCut() {
    // The audio clock is suspended while checking the microphone. Never move the real playback cursor.
    const cut = this.cut, n = cut.frames.length - 1;
    const step = Math.floor((performance.now() - cut.start) * cut.fps / 1000);
    const position = n - Math.abs((cut.offset + step) % (2 * n) - n);
    if (position === cut.position) return;
    cut.position = position;
    this.draw(cut.frames[position].bitmap, null);
  }

  endCut() {
    if (this.cut.pending) {
      // False alarm. The real queue, last picture and clock never advanced.
      this.fade = null;
      const frame = this.loop ? this.loop.frames[this.loop.position] : this.kept.findLast(f => f.time === this.displayed.time);
      if (frame) this.draw(frame.bitmap, null);
    } else {
      this.fadeFrom();
      this.cut.frames.forEach(frame => frame.bitmap.close());
    }
    this.cut = null;
  }

  discard(animate = false) {
    if (animate) this.previewCut();
    if (animate && this.cut?.pending) {
      const cut = this.cut;
      cut.source.splice(cut.first, cut.frames.length); // transfer the bitmaps before closing their stream
      cut.source = null;
      cut.pending = false;
    }
    this.interrupted = Boolean(this.displayed);
    this.silence();
    this.close(animate);
    this.dropSpare();
    this.lineAudio.clear();
    if (this.cut) this.run();
  }

  close(keepCut = false) {
    this.reportMargins(true);
    this.dropSetup();
    this.endZoom();
    if (this.cut && (!keepCut || this.cut.pending)) {
      if (!this.cut.pending) this.cut.frames.forEach(frame => frame.bitmap.close());
      this.cut = null;
    }
    this.samples.clear();
    this.forgetPause();
    this.epoch++;
    this.idles.length = 0;
    this.compressed = [];
    this.decodingCount = 0;
    this.decoding = Promise.resolve();
    this.displayed = null;
    this.resetPacing();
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
    if (!this.cut) this.fade = null;
    [...this.kept, ...this.queue].forEach(frame => frame.bitmap.close());
    this.kept = [];
    this.queue = [];
  }
}
