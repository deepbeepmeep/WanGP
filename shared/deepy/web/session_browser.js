// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Browsing never selects a conversation or changes the live gallery.
(() => {
  const WAC = window.__wangpAssistantChatNS ||= {};
  const view = window.WanGPMediaView;
  const make = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const button = (text, action) => Object.assign(make('button', text), {type:'button', onclick:action});
  const size = bytes => bytes < 1024 ? bytes + ' B' : bytes < 1048576 ? Math.ceil(bytes / 1024) + ' KB' : (bytes / 1048576).toFixed(1) + ' MB';
  const dark = () => document.body.classList.contains('dark') || document.documentElement.matches('.dark, [data-theme=dark]');
  function modal(label) {
    const dialog = make('dialog', null, 'deepy-history');
    dialog.setAttribute('aria-label', label);
    dialog.classList.toggle('is-dark', dark());
    dialog.onclose = () => dialog.remove();
    document.body.append(dialog);
    return dialog;
  }
  function closeButton(dialog) {
    const close = button('×', () => dialog.close());
    close.setAttribute('aria-label', 'Close');
    return close;
  }

  function sessionPrompt(title, submit, message, confirm, value = null) {
    const popup = window.WanGPWorkspacePicker.createDialog('Session name');
    popup.classList.add('dh-confirm');
    popup.setAttribute('aria-label', title);
    popup.onclose = () => popup.remove();
    const form = popup.querySelector('form'), name = form.querySelector('input'), prompt = form.querySelector('p');
    form.querySelector('h2').textContent = title;
    form.querySelector('[type=submit]').textContent = submit;
    name.disabled = name.parentElement.hidden = value === null;
    name.value = value || '';
    prompt.hidden = !message;
    prompt.textContent = message;
    form.onsubmit = event => {
      event.preventDefault();
      if (!name.disabled && !name.value.trim()) return;
      popup.close();
      confirm(name.value.trim());
    };
    popup.showModal();
    if (name.disabled) form.querySelector('[data-cancel]').focus();
    else name.select();
  }

  // An empty welcome screen has nothing to leave. A draft can exist before the first save.
  WAC.confirmResumeSession = (title, resume) => {
    const draft = WAC.requestInput()?.value.trim() || WAC.pendingUploads?.length;
    if (!WAC.activeSessionId && !WAC.state.order.length && !draft) return false;
    const sessionId = WAC.chatSessionId, active = WAC.activeSessionId;
    const target = title ? '“' + title + '”' : 'the selected session';
    const message = 'Leave ' + (draft ? 'the current draft' : 'the current conversation') + ' and resume ' + target + '?';
    sessionPrompt('Resume Session', 'Resume Session', message, () => {
      if (WAC.chatSessionId === sessionId && WAC.activeSessionId === active && WAC.multiSessionEnabled && !WAC.restorationStatus) resume();
    });
    return true;
  };

  // Replay the original button once so Gradio and the web app keep their own handlers.
  let confirmedButton = null;
  WAC.confirmSessionButton = button => {
    if (confirmedButton === button) return false;
    const replay = () => {
      if (!button.isConnected || button.disabled) return;
      confirmedButton = button;
      try { (button.querySelector('button') || button).click(); }
      finally { confirmedButton = null; }
    };
    if (button.id !== 'assistant_chat_reset_button') {
      const picker = button.closest('.chat__session-picker')?.querySelector('select') || document.querySelector('#deepy_session_dropdown input');
      const value = picker?.value;
      return WAC.confirmResumeSession(picker?.selectedOptions?.[0]?.textContent || value, () => {
        if (picker?.value === value) replay();
      });
    }
    const sessionId = WAC.chatSessionId;
    sessionPrompt('New Conversation', 'Start New Conversation', 'Start a new conversation? Your saved conversations will still be available.', () => {
      if (WAC.chatSessionId === sessionId && WAC.multiSessionEnabled && !WAC.queuedEditMessageId) replay();
    });
    return true;
  };

  window.mountSessionBrowser = function (transport, update, workspaces) {
    const picker = document.getElementById('saved-session');
    const WorkspacePicker = window.WanGPWorkspacePicker;
    let sessions = [], archive, active, parked, plugin, generating, dialog, selected, tab, page, loading, panel, list, search, title, action, error, tabs, generation = 0;
    let filter, external, openApp, readOnly;
    const rows = () => external || archive || sessions;
    const selectedRow = () => rows().find(row => row.id === selected);
    const open = button('', () => browse());
    open.title = 'Browse saved sessions';
    open.setAttribute('aria-label', open.title);
    open.className = 'deepy-history-open';
    open.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 11a9 9 0 1 1 2.7 7M3 5v6h6M12 7v5l3 2"/></svg>';
    open.hidden = true;
    if (picker) picker.after(open);
    else {
      open.classList.add('chat__settings-toggle');
      open.append(make('span', 'History', 'chat__settings-toggle-text'));
      document.getElementById('assistant_chat_settings_toggle')?.after(open);
    }

    const playable = item => item.url && ['image', 'video', 'audio'].includes(item.kind);
    const actionIcon = path => '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + path + '"/></svg>';
    function importActions(item) {
      if (!dialog?.open) return [];
      const actions = [];
      if (!['upload', 'file'].includes(item.kind)) {
        actions.push({label:'Add to Gallery', icon:actionIcon('M12 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7M3 17l6-6 7 7 3-3 2 2M18 2v8m-4-4h8'),
          run:(current, trigger) => importItem(current, trigger, workspaces.deepy ? 'deepy_gallery' : 'gallery')});
      }
      actions.push({label:'Attach to Deepy', icon:actionIcon('M21 11.5l-8.5 8.4a6 6 0 0 1-8.5-8.5l9-9a4 4 0 0 1 5.7 5.7l-9 9a2 2 0 0 1-2.9-2.8l8.4-8.4'),
        run:(current, trigger) => importItem(current, trigger, 'chat')});
      return actions;
    }
    async function importItem(item, trigger, destination) {
      const popup = trigger.closest('dialog');
      if (!dialog?.open || loading) return;
      const notice = make('div', 'Copying…', 'dh-transfer');
      notice.setAttribute('role', 'status');
      popup.querySelector('.dh-transfer')?.remove();
      popup.append(notice);
      loading = trigger.disabled = true;
      availability();
      try {
        const state = workspaces.state;
        const workspace = destination === 'gallery' ? state?.selected : state?.deepy_selected;
        const result = await transport.request('history-import', {
          identity:selected, url:new URL(item.url, location.href).pathname, destination,
          chat_session_id:WAC.chatSessionId, workspace:workspace ?? null,
        });
        notice.textContent = result.name + (destination === 'chat' ? ' attached to the current Deepy draft.' : ' added to the current gallery.');
      } catch (e) {
        notice.textContent = e.message;
        notice.classList.add('dh-failed');
      } finally {
        loading = trigger.disabled = false;
        availability();
        setTimeout(() => notice.remove(), 3500);
      }
    }
    function fileLink(item) {
      return Object.assign(make('a', 'Download'), {href:item.url, download:item.name.split('/').pop()});
    }
    function details(item) {
      const query = new URLSearchParams({url:new URL(item.url, location.href).pathname});
      if (dialog?.open && selected) query.set('identity', selected);
      return transport.request('history-preview?' + query);
    }
    function infoFrame(html) {
      const info = make('iframe');
      info.title = 'Media details';
      info.setAttribute('sandbox', '');
      info.srcdoc = view.documentHtml(html);
      return info;
    }
    async function toggleDetails(item, trigger) {
      const header = trigger.parentElement;
      if (header.nextElementSibling.classList.contains('dh-details')) {
        header.nextElementSibling.remove();
        trigger.setAttribute('aria-expanded', 'false');
        return;
      }
      const section = make('section', 'Loading…', 'dh-details');
      header.after(section);
      trigger.setAttribute('aria-expanded', 'true');
      try {
        const data = await details(item);
        if (section.isConnected) section.replaceChildren(data.html ? infoFrame(data.html) : 'No media details available.');
      } catch (e) { section.textContent = e.message; }
    }
    async function openViewer(item, items) {
      const {openMedia} = await import(new URL('assets/media_viewer.js', transport.base).href);
      // The session browser is modal. Give the shared viewer its own top layer and keyboard focus.
      const host = make('dialog', null, 'dh-media');
      host.setAttribute('aria-label', 'Media viewer');
      document.body.append(host);
      const viewer = openMedia(item, {
        items, root:host, onClose:() => host.close(),
        actions:[
          ...importActions(item),
          {label:'Details', icon:actionIcon('M12 9h.01M11 12h1v5h1M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0'), run:toggleDetails},
          {label:'Download', icon:actionIcon('M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4'), run:current => fileLink(current).click()},
        ],
      });
      host.onclose = () => { viewer.close(); host.remove(); };
      host.showModal();
    }
    async function preview(item, items = [item]) {
      const url = new URL(item.url, location.href);
      if (url.origin !== location.origin) return;
      if (playable(item)) {
        try { await openViewer(item, items); }
        catch (e) { if (dialog?.open) error.textContent = e.message; }
        return;
      }
      const popup = modal('File preview');
      popup.classList.add('dh-preview');
      const header = make('header');
      header.append(make('strong', item.name), fileLink(item), closeButton(popup));
      popup.append(header);
      const content = make('section');
      popup.append(content);
      const actions = importActions(item);
      if (actions.length) {
        const controls = make('div', null, 'wangp-workspace-actions dh-import');
        for (const action of actions) {
          const control = button(action.label, () => action.run(item, control));
          controls.append(control);
        }
        popup.append(controls);
      }
      popup.showModal();
      if (item.kind === '3d') content.append(view.mesh({...item, format:item.name.split('.').pop().toLowerCase()}));
      try {
        const data = await details(item);
        if (!popup.open) return;
        if (data.download_only) {
          content.append(make('p', 'Download this file to open it.'));
        } else if (data.text != null) {
          content.append(make('pre', data.text));
          const scans = (data.scans || []).map(scan => ({kind:'image', url:scan.url, name:scan.filename}));
          for (const scan of scans) {
            const page = button('', () => preview(scan, scans));
            page.append(view.media(scan));
            content.append(page);
          }
          if (data.truncated) content.append(make('p', 'Preview limited to 200,000 characters. Download the original for the full document.'));
        } else if (data.html) {
          content.append(infoFrame(data.html));
        }
      } catch (e) { content.append(make('p', e.message)); }
    }
    const original = WAC.openAttachment;
    WAC.openAttachment = link => {
      if (link.dataset.mediaKind !== 'upload') return original?.(link);
      preview({kind:'upload', name:link.querySelector('.chat__attachment-title').textContent, url:link.href});
      return true;
    };

    function availability() {
      if (!dialog?.open) return;
      const busy = generating || plugin || WAC.isAssistantBusy();
      const source = external && selectedRow();
      filter.disabled = !!loading;
      readOnly.hidden = !source;
      openApp.hidden = !source?.url;
      if (source?.url) {
        openApp.href = source.url;
        openApp.textContent = 'Open in ' + source.owner;
      }
      for (const node of dialog.querySelectorAll('footer button')) {
        const blocked = selected === parked || (busy && (node === action || selected === active));
        node.hidden = !!external || (node !== action && !!archive);
        node.disabled = !!external || !selected || blocked || loading;
        node.title = blocked ? (plugin ? 'Wait for the plugin to return to your conversation.' : 'Wait for the current task to finish.') : '';
      }
      if (selected === active) action.disabled = true;
      action.textContent = archive ? 'Restore Session' : selected && selected === active ? 'Current Session' : 'Resume Session';
    }
    function sidebar() {
      list.replaceChildren();
      const query = search.value.toLowerCase().trim();
      const catalog = workspaces.state;
      const source = catalog?.history_groups?.[filter.value];
      const spaces = new Map(catalog?.items.map(item => [external ? item.id : item.deepy_session_id, item]));
      for (const row of rows()) {
        if (!(row.title + ' ' + (row.workspace || '')).toLowerCase().includes(query)) continue;
        const pick = button('', () => choose(row.id));
        pick.setAttribute('aria-current', String(row.id === selected));
        const date = row.updated_at && new Date(row.updated_at);
        const when = date ? (external ? date.toLocaleString() : date.toLocaleDateString()) : '';
        const detail = external ? [row.workspace !== row.title && row.workspace, when].filter(Boolean).join(' · ') :
          row.id === active ? 'Current session' : row.id === parked ? 'Your session · On hold' : when;
        const space = spaces.get(external ? row.workspace_id : row.id);
        const app = space?.icon ? space : source;
        const glyph = WorkspacePicker.iconElement(app?.icon || WorkspacePicker.deepyIcon, catalog?.picker_icons?.[app?.picker_icon]);
        pick.append(glyph, make('span', row.title), make('small', detail));
        list.append(pick);
      }
      if (!list.children.length) list.append(make('p', query ? 'No matching sessions.' : external ? 'No saved plugin sessions yet.' : archive ? 'No archived sessions.' : 'No saved sessions yet.'));
    }
    function choose(id) {
      selected = id;
      title.textContent = selectedRow()?.title || (external ? filter.selectedOptions[0].title : archive ? 'Archived Sessions' : 'Saved Sessions');
      sidebar();
      show(tab);
    }
    async function show(name, index = 0) {
      const ticket = ++generation;
      tab = name;
      page = index;
      error.textContent = '';
      for (const node of tabs.children) node.setAttribute('aria-pressed', String(node.dataset.view === (tab === 'workspace' ? 'media' : tab)));
      panel.replaceChildren();
      availability();
      if (!selected) return;
      const loadingNote = make('p', 'Loading…', 'dh-note');
      panel.append(loadingNote);
      try {
        const data = await transport.request('history/' + encodeURIComponent(selected) + '?' + new URLSearchParams({view:tab, page}));
        if (ticket !== generation || !dialog.open) return;
        if (tab === 'conversation') {
          if (!data.events.length) { loadingNote.textContent = 'No messages in this session yet.'; return; }
          const frame = make('div', null, 'dh-chat');
          panel.replaceChildren(frame);
          window.mountDeepyChat(frame, {
            windowUrl:new URL('window', transport.base), theme:dark() ? 'dark' : 'light', copyRequests:true,
            read:async () => data, onMedia:preview, onError:e => { if (ticket === generation) error.textContent = e.message; }
          }).visible(true);
          return;
        }
        panel.replaceChildren();
        const toolbar = make('div', null, 'dh-tools');
        if (tab !== 'files') {
          for (const [value, text] of [['media', 'Session Media'], ['workspace', 'Entire Workspace']]) {
            const choice = button(text, () => show(value));
            choice.setAttribute('aria-pressed', String(tab === value));
            toolbar.append(choice);
          }
        }
        toolbar.append(make('small', (data.workspace ? data.workspace + ' · ' : '') + data.total + (data.total === 1 ? ' item' : ' items')));
        panel.append(toolbar);
        const grid = make('div', null, tab === 'files' ? 'dh-files' : 'dh-grid');
        const media = data.items.filter(playable);
        for (const item of data.items) {
          if (item.kind === 'video') item.poster = item.thumbnail;
          const card = button('', () => preview(item, media));
          card.title = item.name;
          card.disabled = !item.url;
          if (tab !== 'files' && item.url && (item.thumbnail || item.kind === 'audio')) card.append(view.thumbnail(item));
          card.append(make('span', item.name), make('small', item.url ? size(item.size) : 'Unavailable'));
          grid.append(card);
        }
        if (!data.items.length) grid.append(make('p', tab === 'files' ? 'No files in this session.' : 'No media in this collection.', 'dh-note'));
        panel.append(grid);
        if (data.pages > 1) {
          const pager = make('div', null, 'dh-pages');
          const back = button('Previous', () => show(tab, page - 1)), next = button('Next', () => show(tab, page + 1));
          back.disabled = page === 0;
          next.disabled = page + 1 === data.pages;
          pager.append(back, make('span', (page + 1) + ' / ' + data.pages), next);
          panel.append(pager);
        }
      } catch (e) {
        if (ticket === generation) {
          panel.replaceChildren(make('p', e.message, 'dh-note'));
          if (tab === 'workspace') panel.append(button('Back to Session Media', () => show('media')));
        }
      }
    }
    async function manage(operation, payload) {
      const current = dialog;
      loading = true;
      error.textContent = '';
      availability();
      try {
        const state = await transport.request('control', {action:operation, payload});
        // A catalog edit must not replay the live conversation during a render.
        if (operation === 'resume' || state.active_session_id !== active) update(state);
        else WAC.sessionBrowser.catalog(state);
        if (current !== dialog || !current.open) return;
        if (operation === 'resume') current.close();
        if (operation === 'restore') switchList(null, payload.id);
      } catch (e) { if (current === dialog) error.textContent = e.message; }
      finally { loading = false; availability(); }
    }
    function confirmChange(operation, label) {
      const row = selectedRow();
      const rename = operation === 'rename';
      const note = operation === 'delete' ? 'The session and its files will move to the trash. Its dedicated gallery, if any, will be removed.' :
        'You can restore this conversation and its files from Archived.';
      const message = rename ? '' : label + ' “' + row.title + '”? ' + note + (row.id === active ? ' A new conversation will open.' : '');
      sessionPrompt(label + ' Session', label, message, name => {
        manage(operation, {id:row.id, title:name, confirmed:true, manager:true});
      }, rename ? row.title : null);
    }
    function switchList(saved, id) {
      archive = saved;
      dialog.querySelector('.dh-archive').textContent = archive ? 'Back to Saved' : 'Archived';
      search.value = '';
      choose(id || rows()[0]?.id);
    }
    async function switchSource(event) {
      const picker = event.currentTarget, group = picker.value;
      archive = external = null;
      dialog.querySelector('.dh-archive').hidden = !!group;
      if (!group) return switchList(null);
      external = [];
      switchList(null);
      list.replaceChildren(make('p', 'Loading…'));
      const ticket = ++sourceRevision;
      try {
        const data = await transport.request('history-plugins?' + new URLSearchParams({group}));
        if (ticket !== sourceRevision || !picker.isConnected || picker.value !== group) return;
        external = data;
        choose(rows()[0]?.id);
      } catch (e) {
        if (ticket !== sourceRevision || !picker.isConnected || picker.value !== group) return;
        sidebar();
        error.textContent = e.message;
      }
    }
    let sourceRevision = 0;
    function browse(id) {
      if (dialog?.open || open.hidden) return;
      dialog = modal('Session Browser');
      dialog.innerHTML = '<header><strong>Session Browser</strong><button class="dh-archive" type="button">Archived</button></header><div class="dh-body"><aside><input type="search" placeholder="Search" aria-label="Search sessions"><div class="dh-list"></div></aside><section class="dh-main"><strong></strong><nav></nav><div class="dh-panel"></div><span class="dh-error" role="alert"></span><footer></footer></section></div>';
      const find = selector => dialog.querySelector(selector);
      find('header').append(closeButton(dialog));
      archive = external = null;
      tab = 'conversation';
      filter = make('select');
      filter.setAttribute('aria-label', 'Session source');
      const catalog = workspaces.state;
      const available = new Set(catalog?.items.map(item => item.workspace_provider));
      const sources = [{id:'', name:'My sessions', icon:WorkspacePicker.deepyIcon}];
      for (const [id, group] of Object.entries(catalog?.history_groups || {})) {
        sources.push({...group, id, icon:group.icon || WorkspacePicker.deepyIcon, disabled:!available.has(id)});
      }
      WorkspacePicker.setOptions(filter, sources, catalog?.picker_icons, {showStorage:false});
      filter.hidden = filter.options.length === 1;
      filter.onchange = switchSource;
      const controls = make('div', null, 'dh-filters');
      controls.append(filter, find('input'));
      find('aside').prepend(controls);
      find('.dh-archive').onclick = async event => {
        const node = event.currentTarget;
        if (archive) return switchList(null);
        node.disabled = true;
        try {
          const result = await transport.request('history-archived');
          if (node.isConnected && !external) switchList(result);
        } catch (e) { if (node.isConnected) error.textContent = e.message; }
        finally { node.disabled = false; }
      };
      title = find('.dh-main strong');
      search = find('input'); search.oninput = sidebar;
      list = find('.dh-list'); tabs = find('nav'); panel = find('.dh-panel'); error = find('.dh-error');
      for (const [value, text] of [['conversation', 'Conversation'], ['media', 'Media'], ['files', 'Files']]) {
        const choice = button(text, () => show(value));
        choice.dataset.view = value;
        tabs.append(choice);
      }
      find('footer').className = 'wangp-workspace-actions';
      readOnly = make('small', 'Read only');
      openApp = Object.assign(make('a', '', 'dh-open-app'), {target:'_blank', rel:'noopener'});
      find('footer').append(readOnly, openApp);
      for (const label of ['Rename', 'Archive', 'Delete']) {
        const operation = label.toLowerCase();
        const control = button(label, () => confirmChange(operation, label));
        control.dataset.operation = operation;
        find('footer').append(control);
      }
      action = button('Resume Session', () => {
        const id = selected;
        if (archive) return manage('restore', {id});
        const resume = () => {
          if (dialog.open && !action.disabled && selected === id && !archive) manage('resume', {id});
        };
        if (!WAC.confirmResumeSession(selectedRow().title, resume)) resume();
      });
      find('footer').append(action);
      dialog.showModal();
      choose(id || sessions.find(row => row.id !== active)?.id || sessions[0]?.id);
    }
    document.addEventListener('click', event => {
      const trigger = event.target.closest?.('[data-deepy-browse]');
      if (trigger) browse(trigger.closest('.chat__session-picker')?.querySelector('select')?.value);
    });
    WAC.sessionBrowser = {
      catalog(state) {
        sessions = state.sessions;
        active = state.active_session_id;
        parked = state.parked_session_id;
        plugin = state.plugin_session;
        open.hidden = !state.multi_session || WAC.host()?.dataset.deepyType !== 'prime';
        if (!dialog?.open) return;
        if (open.hidden) {dialog.close(); return;}
        if (!selectedRow()) choose(rows()[0]?.id);
        else {
          title.textContent = selectedRow().title;
          sidebar();
          availability();
        }
      },
      busy(value) { generating = !!value; availability(); },
      availability,
    };
  };
})();
