// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
export function mountConversation(root, conversation, call, onMedia) {
  if (!window.mountDeepyChat) {
    root.textContent = 'Restart WanGP to view this conversation.';
    return null;
  }
  // Only legacy plays have several separate writing journals.
  const select = root.querySelector('select'), notice = root.querySelector('small');
  const label = id => id.split('-').slice(1).join(' ').replace(/^./, c=>c.toUpperCase());
  let writer = '';
  const chat = window.mountDeepyChat(root, {
    onMedia, compact:false,
    onError(error) { notice.textContent = error.message; notice.hidden = false; },
    async read(after) {
      const query = new URLSearchParams({writer,after});
      const data = await call('GET',`api/conversations/${encodeURIComponent(conversation)}/deepy?${query}`);
      if (writer !== query.get('writer')) return;
      if (!after || data.restart) {
        select.replaceChildren(new Option('Current session',''), ...data.choices.map((id,i)=>new Option(`${data.choices.length-i}. ${label(id)}`,id)));
        select.hidden = !data.choices.length;
        select.value = writer;
      }
      notice.hidden = !!(data.next || data.events.length);
      return data;
    },
  });
  select.onchange = () => { writer = select.value; chat.reset(); };
  return {
    visible(show) { chat.visible(show && !!conversation); },
    live(event) {
      if (writer || conversation !== event.conversation) return;
      notice.hidden = true;
      chat.live(event.update);
    },
    finished() { if (!writer) chat.finished(); },
    theme:chat.theme,
  };
}
