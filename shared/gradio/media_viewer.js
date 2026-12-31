// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// A media item in full, for the web apps of WanGP's plugins: a video or a sound plays at once, a picture zooms with the wheel, the buttons or
// a pinch and moves when held (the zoom of WanGP's image gallery). Served next to image_zoom.js / image_zoom.css / media_viewer.css: an app
// serves the four from its assets folder and imports this module.
//
//   openMedia(item, {items, actions, onClose, root})
//     item: {url, kind: "image" | "video" | "audio" | other (a link to the file), name, poster}
//     items: the list item belongs to: the arrows (and the left / right keys) go through it
//     actions: buttons of the viewer's head, [{label, icon (an SVG string, optional), title, run(item, button)}]
//   Returns {close}.

const HERE = import.meta.url;
const ICONS = {
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  left: '<path d="m15 18-6-6 6-6"/>',
  right: '<path d="m9 18 6-6-6-6"/>',
  file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>',
};
export const icon = name => `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ''}</svg>`;
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

let styled = false, zoom = null;
function style() {
  if (styled) return;
  styled = true;
  document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: new URL('./media_viewer.css', HERE).href }));
}
function loadZoom() {  // the gallery's zoom, loaded when a picture first opens
  if (!zoom) {
    document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: new URL('./image_zoom.css', HERE).href }));
    zoom = import(new URL('./image_zoom.js', HERE).href);
  }
  return zoom;
}

export function mediaHtml(item) {
  const src = esc(item.url);
  if (item.kind === 'image') return `<div class="wgp-mv-image modal-image-viewport"><img src="${src}" alt="" draggable="false"></div>`;
  if (item.kind === 'video') return `<video src="${src}" ${item.poster ? `poster="${esc(item.poster)}"` : ''} controls autoplay playsinline></video>`;
  if (item.kind === 'audio') return `<div class="wgp-mv-audio">${item.poster ? `<img src="${esc(item.poster)}" alt="">` : ''}<audio src="${src}" controls autoplay></audio></div>`;
  return `<a class="wgp-mv-file" href="${src}" target="_blank" rel="noopener">${icon('file')}<span>${esc(item.name || 'Open the file')}</span></a>`;
}

export function openMedia(item, { items = [item], actions = [], onClose = null, root = document.body } = {}) {
  style();
  const back = document.createElement('div');
  back.className = 'wgp-mv-back';
  let index = Math.max(0, items.indexOf(item)), image = null, open = true, pressedOutside = false;
  const draw = () => {
    if (image && window.WanGPImageZoom) window.WanGPImageZoom.destroy(image);
    back.querySelector('video, audio')?.pause();
    const current = items[index], several = items.length > 1;
    back.innerHTML = `<div class="wgp-mv" role="dialog" aria-modal="true" aria-label="${esc(current.name || '')}">
        <div class="wgp-mv-head"><b class="wgp-mv-name">${esc(current.name || '')}</b>${several ? `<span class="wgp-mv-count">${index + 1} / ${items.length}</span>` : ''}
          ${actions.map((action, i) => `<button class="wgp-mv-btn wgp-mv-action" data-action="${i}" title="${esc(action.title || action.label)}">${action.icon || ''}<span>${esc(action.label)}</span></button>`).join('')}
          <button class="wgp-mv-btn icon" data-close title="Close (Escape)" aria-label="Close">${icon('x')}</button></div>
        <div class="wgp-mv-body">${mediaHtml(current)}
          ${several ? `<button class="wgp-mv-nav prev" data-step="-1" aria-label="Previous">${icon('left')}</button><button class="wgp-mv-nav next" data-step="1" aria-label="Next">${icon('right')}</button>` : ''}</div></div>`;
    image = back.querySelector('.wgp-mv-image img');
    if (image) loadZoom().then(() => { if (open && image?.isConnected) window.WanGPImageZoom.mount(image, { viewport: image.parentElement }); });
    back.querySelectorAll('[data-action]').forEach(button => button.onclick = () => actions[+button.dataset.action].run(items[index], button));
  };
  const step = delta => { if (items.length > 1) { index = (index + delta + items.length) % items.length; draw(); } };
  const close = () => {
    if (!open) return;
    open = false;
    if (image && window.WanGPImageZoom) window.WanGPImageZoom.destroy(image);
    back.querySelector('video, audio')?.pause();
    back.remove();
    document.removeEventListener('keydown', keys, true);
    onClose?.();
  };
  const keys = event => {
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); }
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.stopPropagation(); step(event.key === 'ArrowLeft' ? -1 : 1); }
  };
  back.addEventListener('pointerdown', event => { pressedOutside = event.target === back; });  // moving a picture and letting go outside it keeps the viewer open
  back.addEventListener('click', event => {
    if (event.target === back && pressedOutside || event.target.closest('[data-close]')) close();
    const nav = event.target.closest('[data-step]');
    if (nav) step(+nav.dataset.step);
  });
  let swipe = null;  // a horizontal swipe on a phone goes to the next or the previous item (not on a zoomed picture)
  back.addEventListener('touchstart', event => { swipe = event.touches.length === 1 ? { x: event.touches[0].clientX, y: event.touches[0].clientY } : null; }, { passive: true });
  back.addEventListener('touchend', event => {
    const touch = event.changedTouches[0];
    if (!swipe || !touch || back.querySelector('.wangp-zoomed')) return;
    const dx = touch.clientX - swipe.x, dy = touch.clientY - swipe.y;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy)) step(dx < 0 ? 1 : -1);
  });
  document.addEventListener('keydown', keys, true);
  draw();
  root.append(back);
  return { close };
}
