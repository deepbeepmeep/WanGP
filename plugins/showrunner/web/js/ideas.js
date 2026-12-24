// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// The showrunner's ideas for a shot or a cast member: a change in words and a concept picture, that changes nothing until the user takes it.
import { state, actions } from './app.js';
import { api } from './api.js';
import { icon, esc, toast, promptDialog } from './ui.js';
import { showItem } from './bin.js';

export function ideasFor(key, id) { return (state.doc.ideas || []).filter(idea => idea[key] === id); }

export function ideasHtml(ideas, useTitle) {
  return ideas.map(idea => `<div class="idea" data-idea="${idea.id}">${idea.picture ? `<img src="${actions.file(idea.picture)}" alt="" data-idea-view title="Look at it closely" loading="lazy">` : ''}
    <div class="idea-text">${esc(idea.text)}</div>
    <div class="idea-actions"><button class="btn small primary" data-idea-use title="${esc(useTitle)}">Use this</button><button class="btn small ghost icon" data-idea-drop title="Dismiss this idea">${icon('x')}</button></div></div>`).join('');
}

export function bindIdeas(root) {
  root.querySelectorAll('[data-idea]').forEach(card => {
    const id = card.dataset.idea;
    card.querySelector('[data-idea-use]').onclick = async event => {
      event.currentTarget.disabled = true;
      try { await api.useIdea(state.pid, id); } catch (error) { toast(error.message, 'error', 6000); event.currentTarget.disabled = false; }
    };
    card.querySelector('[data-idea-drop]').onclick = () => actions.ops([{ op: 'drop_idea', idea: id }]);
    card.querySelector('[data-idea-view]')?.addEventListener('click', () => { const idea = state.doc.ideas.find(item => item.id === id); showItem({ path: idea.picture, kind: 'image', name: idea.text }); });
  });
}

// Asks the showrunner for ideas, with what the user wants them to explore (optional): it records them and changes nothing. hint: what stays the
// same unless the user asks for something else there.
export async function askForIdeas(subject, request, { shots = [], hint = '' } = {}) {
  const wish = await promptDialog({ title: `Ideas for ${subject}`, text: 'The showrunner suggests three, each with a concept picture, and changes nothing: you pick one or dismiss them. Say what they should explore, or leave it empty.' + (hint && ` ${hint}`), placeholder: 'More dramatic, at night, from above…', ok: 'Ask', multiline: true, rows: 3 });
  if (wish === null || wish === undefined) return;
  actions.direct('message', `${request}${wish.trim() ? ` What I want them to explore (where it differs from the rest of this request, follow it): ${wish.trim()}` : ''}`, shots, { label: `Asked the showrunner for ideas for ${subject}${wish.trim() ? `: ${wish.trim()}` : '.'}` });
}
