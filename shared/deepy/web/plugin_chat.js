// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Deepy's read-only window for plugins. Only saved events advance the journal cursor.
// Live chat payloads stay verbatim, including while a snapshot is on the way.
window.mountDeepyChat = function (root, {read, onMedia, onError, seed, compact = true, copyRequests = false, windowUrl = '../deepy/window', theme = document.documentElement.dataset.theme}) {
  let frame, view, open = false, after = 0, pending, gap, version = 0, catchUp = false;
  async function load() {
    if (!view || !open || !root.isConnected) return;
    if (pending) { catchUp = true; return; }
    const token = version;
    pending = [];
    try {
      const data = await read(after);
      if (token !== version || !root.isConnected || !data) return;
      if (data.restart) view.reset();
      if (!after || data.restart) view.replay(data.events);
      else if (data.events.length) view.update({batch: data.events});
      after = data.next;
      seed?.(view);
    } catch (error) {
      if (token === version) onError?.(error);
    } finally {
      if (token === version) {
        const queued = pending;
        pending = null;
        for (const update of queued) view.update(update);
        if (catchUp) { catchUp = false; load(); }
      }
    }
  }

  return {
    visible(now) {
      if (now === open) return;
      open = now;
      if (!open) return;
      if (view) { view.shown(); view.rejoin(); load(); return; }
      if (frame) return;
      frame = document.createElement('iframe');
      frame.setAttribute('aria-label', 'Deepy conversation');
      const params = new URLSearchParams({contour:0, input:0, avatars:0, stop:0, actions:copyRequests ? 'copy' : 0,
        wide:1, font:0.84, compact:Number(compact), theme});
      frame.src = windowUrl + '?' + params;
      frame.addEventListener('load', () => {
        view = frame.contentWindow.DeepyWindow;
        if (!view || !root.isConnected) return;
        view.onGap = () => { clearTimeout(gap); gap = setTimeout(load, 1500); };
        view.onMedia = onMedia;
        load();
      });
      root.append(frame);
    },
    live(update) {
      if (!open || !view) return;
      if (pending) pending.push(update);
      else view.update(update);
    },
    reset() {
      version++;
      after = 0;
      pending = null;
      catchUp = false;
      view?.reset();
      load();
    },
    catchUp: load,
    finished() {
      this.live({type:'status', status:null});
      load();
    },
    theme() { view?.theme(document.documentElement.dataset.theme); },
  };
};
