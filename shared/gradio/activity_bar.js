// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The activity bar an app shows among its buttons: what is being done, its percentage and a detail, over a thin track (.wangp-activity
// in progress.css). A status is {text, detail, progress, busy}: without a progress the track sweeps slowly, busy: false hides it.
// While the page is not visible (its browser tab, or its tab in WanGP), nothing is drawn or moves: it catches up when it is shown again.
const held = new Map();  // bar: its last status, not drawn yet
let away = false;

export const pageVisible = () => !document.hidden && !away;

function draw(bar, { text = '', detail = '', progress = null, busy = true }) {
  const part = name => bar.querySelector(`.wangp-activity-${name}`);
  const write = (node, value) => { if (node.textContent !== value) node.textContent = node.title = value; };
  const track = part('track'), percent = progress == null ? '' : `${Math.round(progress)}%`;
  write(part('text'), text);
  write(part('detail'), detail);
  part('detail').hidden = !detail;
  track.hidden = !busy;
  if (part('percent').textContent === percent) return;
  part('percent').textContent = track.firstElementChild.style.width = percent;
  if (percent) track.setAttribute('aria-valuenow', Math.round(progress));
  else track.removeAttribute('aria-valuenow');
}

export function setActivity(bar, status) {
  if (pageVisible()) draw(bar, status);
  else held.set(bar, status);
}

export function activityBar(status) {
  const bar = document.createElement('div');
  bar.className = 'wangp-activity';
  bar.innerHTML = '<div class="wangp-activity-row"><span class="wangp-activity-text" role="status"></span><span class="wangp-activity-percent"></span></div>'
    + '<span class="wangp-activity-detail"></span><div class="wangp-activity-track" role="progressbar" aria-label="Task Progress"><span></span></div>';
  draw(bar, status);
  return bar;
}

function visibility() {
  document.documentElement.classList.toggle('wangp-page-away', !pageVisible());
  if (!pageVisible()) return;
  held.forEach((status, bar) => draw(bar, status));
  held.clear();
}
document.addEventListener('visibilitychange', visibility);
window.addEventListener('message', event => {  // from WanGP's page: this app's tab is shown or hidden
  if (event.source !== window.parent || event.origin !== location.origin || !event.data?.wangpWebView) return;
  away = event.data.wangpWebView !== 'shown';
  visibility();
});
