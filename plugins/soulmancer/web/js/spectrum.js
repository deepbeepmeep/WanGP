// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// A character's voice as a ring of its frequencies around a glowing core, in the place of its picture (audio-only sessions and the replays
// of their lines). It analyses the speech being heard, in the page: nothing comes from the server. It draws at the video's rate and only
// while there is sound: a moving picture takes GPU time from the models, the ring at rest is drawn once.

const FPS = 24;
const BANDS = 24;               // of the voice, each drawn four times around the ring: low at its sides, high at its top and bottom
const LOW = 90, HIGH = 7200;    // Hz
const RANGE = 36;               // dB under the loudest band of the last moments, where a bar has no length
const TILT = 4.5;               // dB an octave, given back to the high bands (a voice falls by about as much)
const QUIET = -52;              // dB: under it, the bars no longer grow to fill the ring
const SILENCE = -140;           // (digital silence reads as minus infinity)
const PIXELS = 640000;          // of the canvas at most: it is painted without GPU in some browsers
export const COLORS = {         // the ready-made sets: at the ring's sides, between, at its top and bottom
  sunset: ['#ff8a5b', '#ff3d81', '#8b5cf6'], ocean: ['#38e1d0', '#5aa7ff', '#8b5cf6'], spring: ['#ffc24b', '#3ddc97', '#38e1d0'], ember: ['#ffc24b', '#ff7a3d', '#ff3b4e'],
  orchid: ['#ff7ad1', '#b56cff', '#5b7bff'], ice: ['#b9e6ff', '#6fb4ff', '#6a8cff'], gold: ['#ffe39a', '#ffc24b', '#ff9a3d'], silver: ['#eef1fa', '#b9c2d8', '#8f9ab8'],
};
const AUTOMATIC = ['sunset', 'ocean', 'spring'];  // by seat, for the avatars without a color of their own
const still = matchMedia('(prefers-reduced-motion: reduce)');
const mel = hz => Math.log1p(hz / 700);
const blend = (a, b, t) => a.map((value, i) => Math.round(value + (b[i] - value) * t));

// OKLCH: a color's lightness (0 to 1), strength and hue, as the eye sees them
const linear = v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4;
const encoded = v => Math.round(255 * Math.min(1, Math.max(0, v <= .0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - .055)));
function toLch(hex) {
  const [r, g, b] = [1, 3, 5].map(i => linear(parseInt(hex.slice(i, i + 2), 16) / 255));
  const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b), m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b), s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
  const x = 1.9779984951 * l - 2.428592205 * m + .4505937099 * s, y = .0259040371 * l + .7827717662 * m - .808675766 * s;
  return [.2104542553 * l + .793617785 * m - .0040720468 * s, Math.hypot(x, y), Math.atan2(y, x)];
}
function toRgb([lightness, strength, hue]) {
  const x = strength * Math.cos(hue), y = strength * Math.sin(hue);
  const l = (lightness + .3963377774 * x + .2158037573 * y) ** 3, m = (lightness - .1055613458 * x - .0638541728 * y) ** 3, s = (lightness - .0894841775 * x - 1.291485548 * y) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s, -.0041960863 * l - .7034186147 * m + 1.707614701 * s].map(encoded);
}

// The three colors of a ring: a set's, or a color's with its neighbours; bright enough on the dark tile, deep enough on the light theme's
// pale one (yellows stay lighter there: darker, they turn brown).
export function palette(color, light) {
  const [lightness, strength, hue] = COLORS[color] ? [] : toLch(color);
  const colors = COLORS[color]?.map(toLch) ?? [[lightness + .05, strength, hue - .5], [lightness, strength, hue], [lightness - .05, strength, hue + .6]];
  return colors.map(([l, c, h]) => toRgb(light ? [Math.min(l, .61 + .14 * Math.max(0, Math.cos(h - 1.4))), c * 1.1, h] : [Math.max(l, .6), c, h]));
}

// The color of each voice on stage: the avatar's own (an imported avatar may name a set that this version does not have), or an automatic
// one that no other voice has.
export function voiceColors(avatars) {
  const own = avatars.map(({ color }) => color?.startsWith('#') || Object.hasOwn(COLORS, color ?? '') ? color : ''), taken = new Set(own);
  return own.map((color, seat) => {
    color ||= [AUTOMATIC[seat % AUTOMATIC.length], ...AUTOMATIC].find(set => !taken.has(set)) || AUTOMATIC[0];
    taken.add(color);
    return color;
  });
}

export class Spectrum {
  constructor() {
    this.analyser = null;
    this.canvas = null;
    this.color = AUTOMATIC[0];
    this.sounding = false;
    this.timer = null;
    this.values = new Float32Array(BANDS);  // the bars, 0 to 1
    this.peaks = new Float32Array(BANDS);   // the points they leave behind, slower to fall
    this.level = 0;                         // of the whole voice: the core
    this.top = QUIET;
  }

  // canvas: the tile's, another one each time the stage is drawn again. color: a set of COLORS or a color (#rrggbb).
  show(canvas, color) {
    this.canvas = canvas;
    this.color = color;
    canvas.spectrum = this;  // (the page draws it again when its theme changes)
    this.draw();
  }

  // source also feeds the ring; what is heard does not go through it
  listen(source) {
    const { context } = source;
    if (this.analyser?.context !== context) {
      this.analyser = context.createAnalyser();
      this.analyser.fftSize = 2048;
      this.analyser.smoothingTimeConstant = 0;
      this.bins = new Float32Array(this.analyser.frequencyBinCount);
      const step = context.sampleRate / this.analyser.fftSize, low = mel(LOW), width = (mel(HIGH) - low) / BANDS;
      this.edges = Array.from({ length: BANDS + 1 }, (_, i) => Math.expm1(low + width * i) * 700 / step);
      this.tilt = this.edges.map(edge => TILT * Math.log2(edge * step / LOW));
    }
    source.connect(this.analyser);
  }

  sound(on) {
    this.sounding = on;
    if (on && !this.timer && !still.matches) this.timer = setInterval(() => this.tick(), 1000 / FPS);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.sounding = false;
  }

  tick() {
    if (this.sounding && (document.hidden || this.analyser?.context.state !== 'running')) return;  // (paused: the ring holds)
    this.follow(this.sounding && this.analyser ? this.read() : new Float32Array(BANDS));
    if (!this.sounding && this.level < .01 && this.peaks.every(peak => peak < .01)) {
      this.values.fill(0);
      this.peaks.fill(0);
      this.level = 0;
      this.stop();
    }
    this.draw();
  }

  read() {  // the loudness of each band, 0 to 1
    const { bins, edges, tilt } = this;
    this.analyser.getFloatFrequencyData(bins);
    const at = (x) => { const i = Math.floor(x), a = Math.max(SILENCE, bins[i]); return a + (Math.max(SILENCE, bins[i + 1]) - a) * (x - i); };
    const bands = new Float32Array(BANDS);
    for (let b = 0; b < BANDS; b++) {
      let loudest = Math.max(at(edges[b]), at(edges[b + 1]));
      for (let i = Math.ceil(edges[b]); i < edges[b + 1]; i++) loudest = Math.max(loudest, bins[i]);
      bands[b] = loudest + (tilt[b] + tilt[b + 1]) / 2;
    }
    this.top = Math.max(QUIET, this.top - 6 / FPS, ...bands);
    return bands.map(value => Math.min(1, Math.max(0, (value - this.top) / RANGE + 1)) ** 1.5);
  }

  follow(bands) {  // up at once, down slower
    let sum = 0;
    for (let b = 0; b < BANDS; b++) {
      const value = this.values[b] += (bands[b] - this.values[b]) * (bands[b] > this.values[b] ? .75 : .3);
      this.peaks[b] = Math.max(value, this.peaks[b] - .035);
      sum += value;
    }
    this.level += (Math.min(1, sum / BANDS * 1.9) - this.level) * .5;
  }

  draw() {
    const { canvas, level } = this, { clientWidth, clientHeight } = canvas;
    if (!clientWidth || !clientHeight) return;  // (its page is hidden)
    const scale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(PIXELS / (clientWidth * clientHeight)));
    const width = Math.round(clientWidth * scale), height = Math.round(clientHeight * scale);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    const light = document.documentElement.dataset.theme === 'light', key = `${this.color} ${light}`;
    if (this.key !== key) { this.key = key; this.colors = palette(this.color, light); }
    const g = canvas.getContext('2d'), size = Math.min(width, height), x = width / 2, y = height / 2;
    const radius = size * .235 * (1 + .05 * level), reach = size * .2, bar = 2 * Math.PI * radius / (BANDS * 4) * .55;
    const [side, middle, top] = this.colors;
    const at = (t) => t < .5 ? blend(side, middle, t * 2) : blend(middle, top, t * 2 - 1);
    const rgba = (color, alpha) => `rgba(${color},${alpha})`;
    const glow = (r, stops) => {
      const fill = g.createRadialGradient(x, y, 0, x, y, r);
      stops.forEach(([stop, color, alpha]) => fill.addColorStop(stop, rgba(color, alpha)));
      g.fillStyle = fill;
      g.fillRect(x - r, y - r, 2 * r, 2 * r);
    };
    const circle = (r, color, alpha) => {
      g.lineWidth = Math.max(1, size / 500);
      g.strokeStyle = rgba(color, alpha);
      g.beginPath();
      g.arc(x, y, r, 0, 2 * Math.PI);
      g.stroke();
    };
    const rays = (angle, from, to) => {  // the band's four bars
      const path = new Path2D();
      for (const ray of [angle, -angle, Math.PI - angle, Math.PI + angle]) {
        const dx = Math.cos(ray), dy = Math.sin(ray);
        path.moveTo(x + dx * from, y + dy * from);
        path.lineTo(x + dx * to, y + dy * to);
      }
      return path;
    };
    g.clearRect(0, 0, width, height);
    g.globalCompositeOperation = light ? 'source-over' : 'lighter';  // (added up, colors only fade into a pale tile)
    g.lineCap = 'round';
    glow(size / 2, [[0, at(.5), .1 + .3 * level], [.45, at(.6), .05 + .16 * level], [1, at(1), 0]]);
    const core = light ? middle : at(.25);
    glow(radius * (.42 + .3 * level), [[0, blend(at(.3), [255, 255, 255], .25 + .75 * level), .55 + .45 * level], [.3, core, .45 + .4 * level], [1, at(.6), 0]]);
    circle(radius * .86, at(.5), .35);
    for (let b = 0; b < BANDS; b++) {
      const color = at(b / (BANDS - 1)), value = this.values[b], peak = this.peaks[b], angle = (b + .5) / BANDS * Math.PI / 2;
      const path = rays(angle, radius - 1 - reach * .22 * value, radius + 1 + reach * value);
      if (value > .02) { g.strokeStyle = rgba(color, (.1 + .16 * value) * (light ? .55 : 1)); g.lineWidth = bar * 3.2; g.stroke(path); }  // its glow
      g.strokeStyle = rgba(color, .55 + .45 * value);
      g.lineWidth = bar;
      g.stroke(path);
      if (peak < .02) continue;
      const far = radius + reach * peak + bar * 2;
      g.strokeStyle = rgba(color, .2 + .5 * peak);
      g.lineWidth = bar * .8;
      g.stroke(rays(angle, far, far + .01));
    }
    g.globalCompositeOperation = 'source-over';
  }
}
