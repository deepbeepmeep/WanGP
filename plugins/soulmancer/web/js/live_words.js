// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The words of a voice message while the user says it: its sound goes to WanGP from the moment a voice is found, its words so far come back.
const PART = 5;  // microphone frames (20 ms) sent at once

export class LiveWords {
  // show(text) after each reading. The transcript owns the finished message.
  constructor(conversation, rate, show, preview) {
    this.preview = preview;
    this.id = crypto.randomUUID();
    this.show = show;
    this.text = '';
    this.frames = this.samples = 0;  // sent so far
    this.waiting = [];  // until the connection opens
    const page = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${location.pathname.replace(/\/$/, '')}`;
    this.socket = new WebSocket(`${page}/api/session/microphone?${new URLSearchParams({ conversation, message: this.id, rate })}`);
    this.socket.onopen = () => { this.waiting.forEach(part => this.socket.send(part)); this.waiting = null; };
    this.socket.onmessage = ({ data }) => {
      const { text } = JSON.parse(data);
      if (!this.show || !text) return;
      this.text = text;
      this.show(text);
    };
  }

  send(part) {
    if (this.waiting) this.waiting.push(part);
    else if (this.socket.readyState === 1) this.socket.send(part);
  }

  // The message's frames from its start: sends the new ones.
  push(frames, all = false) {
    if (this.drafting && frames.length > this.frames) {
      this.drafting = false;
      this.send(JSON.stringify({ resumed: true }));
    }
    if (frames.length - this.frames < (all ? 1 : PART)) return;
    const added = frames.slice(this.frames), size = added[0].length;
    const sound = new Int16Array(added.length * size);
    added.forEach((frame, i) => { for (let j = 0; j < size; j++) sound[i * size + j] = Math.max(-1, Math.min(1, frame[j])) * 32767; });
    this.frames = frames.length;
    this.samples += sound.length;
    this.send(sound.buffer);
  }

  // The user stopped talking: the message is over here unless more words come.
  pause(frames, remainingMs) {
    this.push(frames, true);
    const preview = this.preview?.();
    this.drafting = preview != null;
    this.send(JSON.stringify({ pause: this.samples, ...(this.drafting ? { preview, remainingMs } : {}) }));
  }

  close() {
    // The final transcript and this preview use different sockets. A late
    // preview can arrive between the transcript event and the upload response.
    if (this.text) this.show?.('');
    this.show = null;
    this.socket.close();
  }
}
