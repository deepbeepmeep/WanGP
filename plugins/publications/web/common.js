// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
export const $ = id => document.getElementById(id);
let noticeTimer = 0;

export function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) key in node ? node[key] = value : node.setAttribute(key, value);
  node.append(...children.filter(child => child !== null));
  return node;
}

export function notice(text) {
  $('notice').textContent = text;
  $('notice').hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 6000);
}

export async function call(path, body) {
  const response = await fetch(path, body === undefined ? {} : { method: 'POST', ...(body instanceof FormData ? { body } : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === 'string' ? detail : `WanGP answered ${response.status}.`);
  }
  return response.json();
}

// The value of the button chosen, '' for Cancel. actions: [[label, value], ...]
export async function ask(title, text, actions) {
  const dialog = $('confirm');
  dialog.querySelector('h2').textContent = title;
  dialog.querySelector('p').textContent = text;
  dialog.querySelector('.actions').replaceChildren(...[['Cancel', ''], ...actions].map(([label, value]) => el('button', { value, textContent: label, className: value ? 'danger' : '' })));
  dialog.returnValue = '';
  dialog.showModal();
  await new Promise(done => { dialog.onclose = done; });
  return dialog.returnValue;
}

export const size = bytes => bytes < 1024 ? `${bytes} B` : bytes < 1048576 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / 1048576).toFixed(1)} MB`;
