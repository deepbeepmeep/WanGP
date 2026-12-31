// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
/* One workspace picker and dialog implementation for both browser interfaces. */
(() => {
  const icons = {
    create: '<path d="M12 5v14M5 12h14"/>',
    rename: '<path d="m15 5 4 4M4 20l4-1L20 7a2.8 2.8 0 0 0-4-4L4 15v5Z"/>',
    delete: '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7"/>',
  };
  function closeTools(tools, restoreFocus = false) {
    tools.classList.remove('is-open');
    const toggle = tools.querySelector('.wangp-workspace-toggle');
    toggle.setAttribute('aria-expanded', 'false');
    if (restoreFocus) toggle.focus({preventScroll: true});
  }
  document.addEventListener('pointerdown', event => {
    document.querySelectorAll('.wangp-workspace-tools.is-open').forEach(tools => {
      if (!tools.contains(event.target)) closeTools(tools);
    });
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    document.querySelectorAll('.wangp-workspace-tools.is-open').forEach(tools => {
      closeTools(tools, true); event.preventDefault();
    });
  });
  function layoutTools(tools) {
    const header = tools.parentElement;
    if (!header.clientWidth || tools.hidden) return;
    // Measure the native tab labels and inline tools, even while collapsed.
    // This switches as soon as they fit, including after a window resize.
    const tabs = header.querySelector('.tab-container[aria-hidden=true]');
    const open = tools.classList.contains('is-open');
    tools.classList.remove('is-compact', 'is-open');
    const tabsWidth = tabs ? tabs.scrollWidth : header.querySelector('[role=tablist]').scrollWidth;
    const compact = header.clientWidth < tabsWidth + tools.getBoundingClientRect().width + 4;
    tools.classList.toggle('is-compact', compact);
    tools.classList.toggle('is-open', compact && open);
    tools.querySelector('.wangp-workspace-toggle').setAttribute('aria-expanded', String(compact && open));
  }
  window.addEventListener('resize', () => document.querySelectorAll('.wangp-workspace-tools').forEach(tools => {closeTools(tools); layoutTools(tools);}));
  document.addEventListener('animationstart', event => {
    if (event.animationName === 'wangp-workspace-ready') layoutTools(event.target);
  });
  class WorkspacePicker {
    constructor(host, request, notice, {deepy = false, management = true, info = null} = {}) {
      this.request = request; this.notice = notice; this.info = info; this.state = null;
      this.deepy = deepy; this.management = management; this.busy = false;
      this.node = document.createElement('div'); this.node.className = 'wangp-workspaces'; this.node.setAttribute('role', 'group'); this.node.setAttribute('aria-label', 'Workspace');
      this.node.innerHTML = '<select aria-label="Workspace" title="Workspace"></select>' + Object.entries(icons).map(([action, path]) => `<button type="button" data-workspace-action="${action}" aria-label="${action === 'create' ? 'Add' : action === 'rename' ? 'Rename' : 'Delete'} workspace" title="${action === 'create' ? 'Add' : action === 'rename' ? 'Rename' : 'Delete'} workspace"><svg viewBox="0 0 24 24" aria-hidden="true">${path}</svg></button>`).join('');
      if (host.matches('#wangp-gallery-tabs [role=tablist]')) {
        this.tools = document.createElement('div'); this.tools.className = 'wangp-workspace-tools';
        const toggle = document.createElement('button'); toggle.type = 'button'; toggle.className = 'wangp-workspace-toggle';
        toggle.title = toggle.ariaLabel = 'Workspace & Actions';
        toggle.setAttribute('aria-expanded', 'false'); toggle.setAttribute('aria-controls', 'wangp-gallery-workspace-controls');
        toggle.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7h7l2-3h9v16H3V7Z"/><path d="M8 12h8M8 16h8"/></svg>';
        this.node.id = 'wangp-gallery-workspace-controls';
        this.tools.append(toggle, this.node);
        host.parentElement.append(this.tools);
        layoutTools(this.tools);
        toggle.onclick = () => {
          const open = this.tools.classList.toggle('is-open');
          toggle.setAttribute('aria-expanded', String(open));
        };
      } else host.append(this.node);
      this.select = this.node.querySelector('select');
      this.select.onchange = async () => {
        const id = this.select.value;
        this.select.value = this.deepy ? this.state.deepy_selected || '' : this.state.selected;
        await this.commit('select', {id});
      };
      this.node.addEventListener('click', event => {
        event.stopPropagation();
        const action = event.target.closest('[data-workspace-action]')?.dataset.workspaceAction;
        if (action) this.open(action);
      });
      this.dialog = WorkspacePicker.createDialog('Workspace name');
      this.dialog.querySelector('form').onsubmit = async event => {
        event.preventDefault();
        const payload = {...this.target, name: this.dialog.querySelector('input').value};
        if (await this.commit(this.dialog.dataset.action, payload)) this.dialog.close();
      };
    }
    static createDialog(label) {
      const dialog = document.createElement('dialog');
      dialog.className = 'wangp-workspace-dialog';
      dialog.innerHTML = '<form><h2></h2><div class="wangp-workspace-body"><p></p><label><input maxlength="120" autocomplete="off" required></label><div class="wangp-workspace-error" role="alert" hidden></div><div class="wangp-workspace-actions"><button type="button" data-cancel>Cancel</button><button type="submit">Save</button></div></div></form>';
      dialog.querySelector('label').prepend(label);
      dialog.querySelector('[data-cancel]').onclick = () => dialog.close();
      document.body.append(dialog);
      return dialog;
    }
    static get deepyIcon() { return '🤖'; }
    static iconElement(icon, src, badge = '', live = false) {
      const glyph = document.createElement('span');
      glyph.className = 'wangp-workspace-icon' + (live ? ' is-live' : '');
      glyph.setAttribute('aria-hidden', 'true');
      if (src) {
        const image = document.createElement('img');
        image.src = src;
        image.alt = icon;
        glyph.append(image);
      } else glyph.textContent = icon;
      if (badge) glyph.dataset.storageIcon = badge;
      return glyph;
    }
    static setOptions(select, items, images = {}, {showStorage = true} = {}) {
      // Native selects without rich option support still get the emoji and the Live label.
      const rich = window.HTMLSelectedContentElement && CSS.supports('appearance', 'base-select') && CSS.supports('selector(::picker(select))');
      // Replacing selectedcontent on a refresh leaves Chromium's closed picker blank.
      select.options.length = 0;
      if (rich && !select.querySelector('selectedcontent')) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'wangp-workspace-value';
        button.append(document.createElement('selectedcontent'));
        select.append(button);
      }
      select.append(...items.map(item => {
        const live = item.live_deepy || item.live_mcp;
        const dedicated = item.storage_mode === 'dedicated';
        const storageIcon = dedicated ? '📁' : '🔗';
        const icon = item.icon || (item.mcp_agent_id || item.live_mcp ? '🔌' : live || item.deepy_session_id || item.workspace_provider ? WorkspacePicker.deepyIcon : storageIcon);
        // App galleries always have a dedicated folder. A new chat has no workspace yet.
        const badge = showStorage && item.id && !item.workspace_provider && icon !== storageIcon ? storageIcon : '';
        const label = item.name + (!rich && live ? ' · Live' : '');
        const option = new Option(rich ? '' : icon + badge + ' ' + label, item.id);
        option.hidden = !!item.hidden;
        option.disabled = !!item.disabled;
        option.title = item.name + (showStorage && item.id ? dedicated ? ' · Dedicated folder' : ' · Shared output folders' : '');
        const activity = item.live_deepy ? ' · Active Deepy workspace' : item.live_mcp ? ' · Active MCP workspace' : '';
        option.setAttribute('aria-label', option.title + activity);
        if (!rich) return option;
        const glyph = WorkspacePicker.iconElement(icon, images[item.picker_icon], badge, live);
        const name = document.createElement('span');
        name.textContent = label;
        option.append(glyph, ' ', name);
        return option;
      }));
    }
    availability() {
      const locked = this.deepy && !!this.state?.deepy_locked;
      this.select.disabled = this.busy || locked;
      const current = this.state?.items.find(item => item.id === this.select.value);
      this.node.querySelectorAll('[data-workspace-action]').forEach(node => {
        node.hidden = locked || !this.management;
        node.disabled = this.busy || (node.dataset.workspaceAction === 'delete' && !!(current?.live_deepy || current?.live_mcp));
      });
      if (locked && this.dialog.open) this.dialog.close();
    }
    render(state, reset = false) {
      if (!reset && state && this.state && state.revision < this.state.revision) return;
      this.node.hidden = !state;
      if (this.tools) this.tools.hidden = !state;
      if (this.tools) layoutTools(this.tools);
      if (!state) return;
      this.state = state;
      const selected = this.deepy ? state.deepy_selected : state.selected;
      const main = this.management && state.main ? new Set(state.main) : null;
      const items = main ? state.items.filter(item => main.has(item.id)) : [...state.items];
      // The manager can open a historical workspace. Keep its closed label without listing extra history.
      if (main && selected && !main.has(selected)) items.push({...state.items.find(item => item.id === selected), hidden:true});
      if (selected === null) items.unshift({id:'', icon:WorkspacePicker.deepyIcon, name:'New Deepy session'});
      const choices = JSON.stringify(items);
      if (choices !== this.choices) {
        WorkspacePicker.setOptions(this.select, items, state.picker_icons);
        this.choices = choices;
      }
      this.select.value = selected || '';
      this.select.title = this.select.selectedOptions[0].title;
      this.availability();
    }
    async open(action, manager = false) {
      if (this.tools) closeTools(this.tools);
      const current = this.state.items.find(item => item.id === this.select.value);
      const removing = action === 'delete';
      const target = this.target = {id: current.id, context: manager ? 'manager' : this.deepy ? 'deepy' : 'gallery'};
      if (action === 'rename' && current.deepy_session_id) target.deepy_session_id = current.deepy_session_id;
      this.dialog.dataset.action = action;
      this.dialog.querySelector('h2').textContent = action === 'create' ? 'Add workspace' : removing ? 'Delete workspace' : 'Rename workspace';
      const prompt = this.dialog.querySelector('p');
      const preview = removing && (current.deepy_session_id || current.workspace_provider);
      prompt.textContent = removing ? `Delete “${current.name}”? ` + (preview ? 'Checking linked data…' : 'The media files will stay on disk.') :
        action === 'create' ? 'Create an empty gallery workspace.' : current.deepy_session_id ? 'This also renames the linked Deepy session.' : 'Choose a new name for this workspace.';
      const input = this.dialog.querySelector('input');
      input.disabled = removing; input.closest('label').hidden = removing;
      input.value = action === 'create' ? '' : current.name;
      const submit = this.dialog.querySelector('button[type=submit]');
      submit.textContent = removing ? 'Delete' : action === 'create' ? 'Create' : 'Save';
      submit.disabled = !!preview;
      this.dialog.querySelector('[role=alert]').hidden = true;
      this.dialog.showModal();
      if (!removing) {input.focus(); input.select();}
      else this.dialog.querySelector('[data-cancel]').focus();
      if (preview) {
        try {
          const details = await this.request('workspaces/delete_preview', target);
          if (target !== this.target || !this.dialog.open) return;
          prompt.textContent = `Delete “${current.name}”? ${details.warning}`;
          target.confirmation = details.confirmation;
          submit.disabled = false;
        } catch (error) {
          if (target === this.target) prompt.textContent = error.message;
        }
      }
    }
    async commit(action, payload) {
      this.busy = true; this.availability();
      this.dialog.querySelector('button[type=submit]').disabled = true;
      try {
        this.render(await this.request('workspaces/' + action, {context: this.deepy ? 'deepy' : 'gallery', ...payload}));
        return true;
      } catch (error) {
        if (this.info && payload.context !== 'manager' && (action === 'rename' || action === 'delete')) this.info(error.message);
        else if (this.dialog.open) {
          const target = this.dialog.querySelector('[role=alert]'); target.textContent = error.message; target.hidden = false;
        } else this.notice(error.message);
        return false;
      } finally {
        this.busy = false; this.availability();
        this.dialog.querySelector('button[type=submit]').disabled = false;
      }
    }
  }
  window.WanGPWorkspacePicker = WorkspacePicker;
})();
