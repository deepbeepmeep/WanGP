// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Deepy panel: Deepy's own window on the production's conversation, read only: its thoughts and every step, as they are written.
import { state, deepyWait } from './app.js';
import { api } from './api.js';
import { mediaPopup } from './ui.js';

export function mountConversation(root) {
  if (!window.mountDeepyChat) {
    root.textContent = 'Restart WanGP to view this conversation.';
    return null;
  }
  // What a window opening in the middle of a step has not heard yet.
  function seed(view) {
    if (!state.live.running) return;
    if (state.live.stats) view.update({ type: 'stats', stats: { ...state.live.stats, visible: true } });
    if (state.live.status) view.update({ type: 'status', status: { ...state.live.status, visible: true } });
    if (deepyWait(state.live)) view.update({ type: 'status', status: { visible: true, kind: 'loading', text: deepyWait(state.live), progress: state.live.status?.progress } });
  }

  return window.mountDeepyChat(root, {
    onMedia: mediaPopup, seed,
    async read(after) {
      const pid = state.pid, data = await api.conversation(pid, after);
      if (pid === state.pid) return data;
    },
  });
}
