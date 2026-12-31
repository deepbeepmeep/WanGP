# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Workspace lifecycle shared by native Gradio and standalone Web access."""
import hashlib
import json
import logging
from contextlib import nullcontext
from pathlib import Path

from shared.deepy import chat, media_registry, session_store
from shared.deepy.errors import DeepyBusy
from shared.utils.workspaces import ARCHIVE_AFTER_DAYS_KEY, WorkspaceStore, capture_gallery, load_gallery
from shared.utils.media_settings import MediaSettingsCache
from shared.utils.plugins import get_workspace_providers
from shared.utils.workspace_storage import GALLERY_KEYS, STORAGE_KEY, background_gallery, register_host, output_config


class WorkspaceSupport:
    workspaces = None
    background_agents = True  # external agents never switch the gallery a user is viewing

    def configure_workspaces(self, root):
        with self._mutation_lock:
            self.workspaces = WorkspaceStore(root, self._deps.get_server_config().get(STORAGE_KEY, 'shared'))
            self._mcp_connections = {}
            self._last_workspaces = {}
            providers = get_workspace_providers()
            for record in self.workspaces.records.values():
                self.workspaces.identify_provider(record['id'], providers)
                self.workspaces.migrate_plugin_title(record['id'], providers)
            register_host(self)
            self._archive_old_workspaces()
            self._deps.controller.workspace_host = self
            self._workspace_settings = MediaSettingsCache(lambda path: self._deps.get_settings_from_file(self._state, path, False, False, False)[0])
            self._web_gallery_cache = None
            self._empty_gallery = load_gallery({'gallery': {}}, self._workspace_settings)
            self.workspace_revision = 0
            saved_id = self._deps.get_server_config().get('last_workspace_id')
            self.workspace_id = saved_id if saved_id in self.workspaces.records else self.workspaces.catalog()[0]['id']
            self._apply_workspace(self.workspace_id, associate=False)  # a conversation takes its workspace at its first request (ensure_session_workspace)
            self._deps.callbacks.emit('save_workspace_choice', self.workspace_id)

    def _archive_old_workspaces(self):
        # Startup only: manifests already loaded by WorkspaceStore are enough.
        # Never inspect thumbnails, media metadata, or conversation context here.
        logger = logging.getLogger('wangp.workspaces')
        try:
            expired = self.workspaces.expired(self._deps.get_server_config().get(ARCHIVE_AFTER_DAYS_KEY, 0))
        except ValueError as error:
            logger.warning('Workspace auto-archive skipped: %s', error)
            return
        for workspace_id in expired:
            record = self.workspaces.get(workspace_id)
            owner = record.get('deepy_session_id')
            try:
                with session_store.archiving_session(owner) if owner else nullcontext():
                    self.workspaces.archive(workspace_id)
            except Exception as error:
                logger.warning('Could not archive workspace %r: %s', record['name'], error)
        if not self.workspaces.records:
            self.workspaces.create('Default')

    def note_workspace_session(self, workspace_id):
        record = self.workspaces.records[workspace_id]
        group = self._workspace_group(record)
        if group != 'users' and self._last_workspaces.get(group) != workspace_id:
            self.workspaces.mark_session(workspace_id)
            self._last_workspaces[group] = workspace_id

    def mcp_workspace(self, connection, workspace_id=None):
        """A transport may multiplex several agent contexts until it disconnects."""
        with self._mutation_lock:
            if workspace_id is None:
                if not self._mcp_connections.pop(connection, None):
                    return
            else:
                self.workspaces.get(workspace_id)
                active = self._mcp_connections.setdefault(connection, set())
                group = self._workspace_group(self.workspaces.records[workspace_id])
                if workspace_id in active and (group == 'users' or self._last_workspaces.get(group) == workspace_id):
                    return
                active.add(workspace_id)
                self.note_workspace_session(workspace_id)
            self.publish_workspaces()

    @staticmethod
    def _workspace_group(item):
        return item.get('workspace_provider') or ('deepy' if item.get('deepy_session_id') else 'mcp' if item.get('mcp_agent_id') else 'users')

    def _workspace_choices(self, items, assigned):
        groups = {'users': 'Users', 'deepy': 'Deepy', 'mcp': 'MCP'}
        providers = get_workspace_providers()
        history_groups = {}
        images = {}
        for key, provider in providers.items():
            groups[key] = provider.label
            if provider.history_sessions:
                owner = provider.app_name
                name = owner + ' · ' + provider.label if owner and owner != provider.label else provider.label
                history_groups[key] = {'name': name, 'icon': provider.icon or provider.plugin_icon}
                if provider.picker_image:
                    images[key] = provider.picker_image
                    history_groups[key]['picker_icon'] = key
        # Keep catalog order, independent of which records represent each app.
        latest = {}
        for item in items:
            key = self._workspace_group(item)
            identity = item['id']
            record = self.workspaces.records[identity]
            # A renamed app may recognize a previous default icon without taking
            # ownership of old folders or changing any saved workspace metadata.
            source = key
            if key not in providers and key not in ('deepy', 'mcp') and item.get('storage_mode') == 'dedicated':
                folder = Path(record['folder'])
                if folder.is_absolute():
                    for name, candidate in providers.items():
                        if candidate.legacy_icon and candidate.legacy_icon(folder, item.get('icon')):
                            source = name
                            item['icon'] = candidate.icon
                            break
            provider = providers.get(source)
            if provider and provider.picker_image and item.get('icon') == provider.icon:
                images[source] = provider.picker_image
                item['picker_icon'] = source
            if key == 'users':
                continue
            groups.setdefault(key, record.get('workspace_provider_label', key.partition(':')[0]))
            priority = (bool(item.get('live_deepy') or item.get('live_mcp')), identity == assigned,
                        self._last_workspaces.get(key) == identity, record.get('last_session', record['last_activity']))
            if key not in latest or priority > latest[key][0]:
                latest[key] = priority, identity
        visible = {identity for _, identity in latest.values()}
        return groups, [item['id'] for item in items if self._workspace_group(item) == 'users' or item['id'] in visible], images, history_groups

    def workspace_snapshot(self):
        if self.workspaces is None:
            return None
        with self._mutation_lock:
            owned = self.workspaces.for_session(self._session.storage_session_id)
            preview = self._idle_plugin_chat
            plugin = bool(self._session.plugin_agent_id or preview)
            locked = not plugin and self._deepy_workspace_locked()
            assigned = preview.workspace_id if preview else owned['id'] if owned else None
            destination = assigned if locked or plugin else self._session.gallery_workspace_id or self.workspace_id
            # A held plugin session stays live between turns, even when both pickers browse elsewhere.
            items = self.workspaces.catalog()
            agents = set().union(*self._mcp_connections.values())
            for item in items:
                if (self._threads or plugin or self._session.worker_active or self._session.queued_job_count) and item['id'] == destination:
                    item['live_deepy'] = True
                # Detached generations can outlive the MCP transport that submitted them.
                if item['id'] in agents or not item.get('live_deepy') and background_gallery(self, item['id']) is not None:
                    item['live_mcp'] = True
            groups, main, images, history_groups = self._workspace_choices(items, assigned)
            return {'revision': self.workspace_revision, 'selected': self.workspace_id, 'items': items, 'session_workspace_id': assigned,
                    'groups': groups, 'main': main, 'picker_icons': images, 'history_groups': history_groups,
                    'deepy_locked': locked, 'deepy_selected': self.workspace_id if plugin else destination}

    def deepy_workspace_id(self):
        owned = self.workspaces.for_session(self._session.storage_session_id)
        return owned['id'] if owned else self._session.gallery_workspace_id or self.workspace_id

    def media_workspace_id(self, from_chat):
        # Deepy's picker can point to a different workspace from the visible Gradio
        # gallery. During a plugin job the picker stays on the user's gallery.
        if not from_chat and (self._session.plugin_agent_id or self._idle_plugin_chat):
            return self.workspace_id
        return self.deepy_workspace_id()

    def save_background(self, workspace_id, gallery):
        with self._mutation_lock:
            if workspace_id == self.workspace_id:
                self.publish('gallery', self.gallery_snapshot())  # saves the visible gallery with the user's selection
            elif self.workspaces.save(workspace_id, capture_gallery(gallery)):
                self.publish_workspaces()

    def workspace_output_config(self, workspace_id=None):
        return output_config(self._deps.get_server_config(), binding=(self, workspace_id or self.workspace_id))

    def activate_workspace(self, workspace_id, *, execution=False):
        """Activate a bound operation without reassigning Deepy's conversation."""
        with self._mutation_lock:
            self.workspaces.get(workspace_id)
            if workspace_id == self.workspace_id:
                return
            if not execution:
                self.require_idle()
            self.save_workspace()
            self._apply_workspace(workspace_id, associate=False)
            self._deps.callbacks.emit('save_workspace_choice', workspace_id)
            self.publish_workspaces()
            self.publish('gallery', self.gallery_snapshot())
            if hasattr(self, 'host_changed'):
                self.host_changed()

    def gallery_snapshot(self):
        with self._mutation_lock:
            if self.workspaces is None or self._session.plugin_agent_id or self._idle_plugin_chat:
                return self.gallery.snapshot()
            owned = self.workspaces.for_session(self._session.storage_session_id)
            if not self._deepy_workspace_locked():
                workspace_id = self.deepy_workspace_id()
                if workspace_id == self.workspace_id:
                    return self.gallery.snapshot()
                return self.gallery.snapshot(load_gallery(self.workspaces.get(workspace_id), self._workspace_settings))
            if owned is None:
                return self.gallery.snapshot(self._empty_gallery)
            if owned['id'] == self.workspace_id:
                return self.gallery.snapshot()
            # Main Gradio browsing does not redirect Deepy's gallery. Reuse the
            # same lazy adapter and reload this view only when its manifest changes.
            if self._web_gallery_cache is None or self._web_gallery_cache[0] != owned:
                self._web_gallery_cache = (owned, load_gallery(owned, self._workspace_settings))
            return self.gallery.snapshot(self._web_gallery_cache[1])

    def prepare_media_workspace(self):
        if self.workspaces is None or self._session.plugin_agent_id or self._idle_plugin_chat:
            return
        # An import may create Deepy's workspace while a render owns the main
        # gallery. Write to it in place and leave activation to the next turn.
        activate = not (self.generation_running or self.conversation_busy)
        if not self._deepy_workspace_locked():
            if activate:
                self.activate_workspace(self.deepy_workspace_id())
            return
        controller, session = self._deps.controller, self._session
        owned = self.workspaces.for_session(session.storage_session_id)
        if owned is not None and (not activate or owned['id'] == self.workspace_id):
            return
        if owned is None and not controller.dedicated_workspace_enabled():
            raise DeepyBusy('Restart WanGP to activate dedicated workspaces before importing into Deepy.')
        if not session.storage_session_id:
            # Import is meaningful content: persist a blank session and give its
            # workspace a provisional title, without starting the engine.
            session_store.ensure_session(session, '', controller.get_deepy_type(), session.gallery_media_mode, media_import=True)
            self.publish('chat', chat.build_sync_event(session))
        self.ensure_session_workspace(activate=activate)

    def _deepy_workspace_locked(self):
        # Follow the running mode; saved preferences may await Save or restart.
        if self._session.plugin_agent_id:
            return False  # both pickers browse the user's galleries while the plugin keeps its lease
        return bool(self.workspaces.for_session(self._session.storage_session_id)) or self._deps.controller.dedicated_workspace_enabled()

    def publish_workspaces(self):
        if self.workspaces is not None:
            with self._mutation_lock:
                self.workspace_revision += 1
                self.publish('workspaces', self.workspace_snapshot())

    def save_workspace(self):
        if self.workspaces is not None:
            with self._mutation_lock:
                captured = capture_gallery(self._state['gen'])
                # The lists are shared with a background writer, but selection and tab are scalars.
                live = background_gallery(self, self.workspace_id)
                if live is not None:
                    live.update({key: self._state['gen'][key] for key in GALLERY_KEYS})
                changed = self.workspaces.save(self.workspace_id, captured)
                record = self.workspaces.get(self.workspace_id)
                if changed and record['gallery'] != captured:  # a selection leaves the manifest's files as they are
                    gallery = load_gallery(record, self._workspace_settings)
                    # Retained missing files change the manifest, not the live view.
                    # Keep its lists and metadata stable while generations record outputs.
                    if capture_gallery(gallery) != captured:
                        self._state['gen'].update(gallery)
                if changed:
                    self.publish_workspaces()

    def _allow_workspace_media(self, record):
        if 'folder' in record:
            self._deps.callbacks.emit('allow_workspace_media', str(self.workspaces._directory(record)))

    def _apply_workspace(self, workspace_id, *, associate=True):
        record = self.workspaces.get(workspace_id)
        self._allow_workspace_media(record)
        # An agent recording in this workspace keeps its lists: share them so its outputs appear live.
        gallery = background_gallery(self, workspace_id)
        if gallery is None:
            gallery = load_gallery(record, self._workspace_settings)
        self._state['gen'].update(gallery)
        self._state['gen']['refresh_tab'] = False
        self.workspace_id = workspace_id
        owned = self.workspaces.for_session(self._session.storage_session_id)
        if associate:
            # A conversation awaiting its dedicated workspace has chosen no ordinary one.
            self._session.gallery_workspace_id = owned['id'] if owned else '' if self._deps.controller.dedicated_workspace_enabled() else workspace_id
            media_registry.sync_tool_call_gallery_media(self._session, self._state['gen'])

    def validate_session_workspace(self, workspace_id):
        if workspace_id is not None and not isinstance(workspace_id, str):
            raise ValueError('Invalid workspace identifier in the saved Deepy session.')
        # Dedicated mode resolves by session ownership, never by an imported
        # session's old gallery reference (which may come from another machine).
        if workspace_id and not self._deps.controller.dedicated_workspace_enabled() and workspace_id not in self.workspaces.records:
            raise ValueError('The workspace saved with this Deepy session no longer exists. Restore that workspace before resuming the session.')

    def restore_session_workspace(self, workspace_id):
        if self._deps.controller.dedicated_workspace_enabled() or self.workspaces.for_session(self._session.storage_session_id):
            self.ensure_session_workspace()
            return
        # Older sessions have no association and keep the current workspace.
        if workspace_id and workspace_id != self.workspace_id:
            self.save_workspace()
            self._apply_workspace(workspace_id)
            self._deps.callbacks.emit('save_workspace_choice', workspace_id)
            self.publish_workspaces()
        self._session.gallery_workspace_id = self.workspace_id

    def ensure_session_workspace(self, *, activate=True):
        session = self._session
        if session.plugin_agent_id:
            return  # the job already has its workspace, independent of either gallery picker
        if activate and not self._deepy_workspace_locked() and self.deepy_workspace_id() != self.workspace_id:
            if self.generation_running:
                raise DeepyBusy('Wait for the current generation before starting Deepy in another workspace.')
            self.activate_workspace(self.deepy_workspace_id(), execution=True)
        if not self._deepy_workspace_locked() and not session.gallery_workspace_id:
            # Deepy keeps the workspace shown when it starts working; later gallery browsing does not move it.
            session.gallery_workspace_id = self.workspace_id
        if not session.storage_session_id:
            return
        with self._mutation_lock:
            owned = self.workspaces.for_session(session.storage_session_id)
            if owned is None:
                if not self._deps.controller.dedicated_workspace_enabled():
                    return
                # A new conversation gets an empty collection; never adopt the
                # previous session's gallery, even when restoring an old session.
                self.workspaces.default_mode = self._deps.get_server_config().get(STORAGE_KEY, 'shared')
                workspace_id = self.workspaces.create(session.storage_title, deepy_session_id=session.storage_session_id)
            else:
                workspace_id = owned['id']
                # A workspace lent to a plugin job keeps its own name.
                if owned.get('deepy_session_id') == session.storage_session_id and owned['name'] != session.storage_title:
                    self.workspaces.rename(workspace_id, session.storage_title, deepy_session_id=session.storage_session_id)
                    self.publish_workspaces()
            self.note_workspace_session(workspace_id)
            if workspace_id == self.workspace_id and session.gallery_workspace_id == workspace_id:
                return
            if activate and workspace_id != self.workspace_id:
                if self.generation_running:
                    raise DeepyBusy('Wait for the current generation before starting Deepy in another workspace.')
                self.save_workspace()
                self._apply_workspace(workspace_id)
                self._deps.callbacks.emit('save_workspace_choice', workspace_id)
                self.publish('gallery', self.gallery_snapshot())
            session.gallery_workspace_id = workspace_id
            self.publish_workspaces()
            session_store.schedule_autosave(session)

    def rename_session_workspace(self, session_id, title):
        with self._mutation_lock:
            owned = self.workspaces.for_session(session_id)
            if owned is not None:
                self.workspaces.rename(owned['id'], title, deepy_session_id=session_id)
                self.publish_workspaces()

    def require_workspace_deletable(self, workspace_id):
        if background_gallery(self, workspace_id) is not None or self._idle_plugin_chat and self._idle_plugin_chat.workspace_id == workspace_id:
            raise DeepyBusy('An agent is recording media in this workspace. Delete it once the agent work finishes.')
        if any(workspace_id in active for active in self._mcp_connections.values()):
            raise DeepyBusy('Disconnect the MCP session using this workspace before deleting it.')
        if (self._session.plugin_agent_id or self._threads or self._session.worker_active or self._session.queued_job_count) and self.deepy_workspace_id() == workspace_id:
            raise DeepyBusy('Stop the live Deepy session before deleting its workspace.')
        if any(task.get('workspace_id') == workspace_id for task in self._state['gen'].get('queue', ())):
            raise DeepyBusy('Finish or remove the queued jobs for this workspace before deleting it.')
        if self.workspace_id == workspace_id and self.generation_running and not self._state['gen'].get('api_active_queue_task', {}).get('workspace_background'):
            raise DeepyBusy('Wait for the current generation before deleting its workspace.')

    def _workspace_provider(self, record):
        provider = get_workspace_providers().get(record['workspace_provider'])
        if provider is None:
            raise ValueError('Enable the plugin that owns this workspace before deleting it.')
        folder = self.workspaces.media_dir(record['id'])
        if folder is None or not provider.owns_folder(folder):
            raise ValueError('The plugin could not verify the workspace folder. Check its storage settings.')
        return provider, folder

    def _workspace_deletion(self, record):
        provider_id = record.get('workspace_provider')
        session_id = record.get('deepy_session_id')
        delete = None
        if provider_id:
            provider, folder = self._workspace_provider(record)
            warning, targets, delete = provider.prepare_delete(folder)
        elif session_id:
            warning = 'The linked Deepy session, including its chat and private files, will also move to the trash. Gallery files outside the session will stay on disk.'
            targets = [session_id]
        else:
            return {'warning': 'The media files will stay on disk.'}, None
        # Recompute at confirmation so new conversations cannot be swept up by a stale dialog.
        scope = json.dumps([record['id'], record['name'], provider_id, warning, targets])
        return {'warning': warning, 'confirmation': hashlib.sha256(scope.encode()).hexdigest()}, delete

    def _remove_workspace(self, workspace_id, *, manager=False, session_id=None, archive=False):
        before = self.workspace_snapshot()
        group = self._workspace_group(self.workspaces.records[workspace_id])

        def choices(snapshot):
            if manager:
                matching = [item['id'] for item in snapshot['items'] if self._workspace_group(item) == group]
                if matching:
                    return matching
            return snapshot['main']

        previous = choices(before)
        # A historical workspace opened from the manager shares its group's slot in the main picker.
        if workspace_id in previous:
            index = previous.index(workspace_id)
        else:
            index = next(i for i, key in enumerate(previous) if self._workspace_group(self.workspaces.records[key]) == group)
        if archive:
            self.workspaces.archive(workspace_id)
            if not self.workspaces.records:
                self.workspaces.create('Default')
        else:
            self.workspaces.delete(workspace_id, deepy_session_id=session_id)
        remaining = choices(self.workspace_snapshot())
        return remaining[min(index, len(remaining) - 1)]

    def delete_session_workspace(self, session_id, *, manager=False):
        with self._mutation_lock:
            owned = self.workspaces.for_session(session_id)
            if owned is not None:
                self._remove_linked_workspace(owned['id'], manager=manager, session_id=session_id)

    def _remove_linked_workspace(self, workspace_id, *, manager=False, session_id=None, archive=False):
        replacement = self._remove_workspace(workspace_id, manager=manager, session_id=session_id, archive=archive)
        # A different conversation in selectable mode may also have been using this gallery.
        if self._session.gallery_workspace_id == workspace_id:
            with self._session.turn_lock:
                self._session.pending_chat_media[:] = [item for item in self._session.pending_chat_media if item.get('document')]
                self._session.gallery_workspace_id = replacement if self.workspace_id == workspace_id else self.workspace_id
            session_store.schedule_autosave(self._session)
        if self.workspace_id == workspace_id:
            self._apply_workspace(replacement, associate=False)
            self._deps.callbacks.emit('save_workspace_choice', self.workspace_id)
            self.publish('gallery', self.gallery_snapshot())
            if hasattr(self, 'host_changed'):
                self.host_changed()
        self.publish_workspaces()

    def workspace_control(self, action, payload):
        if self.workspaces is None:
            raise ValueError('Workspaces are not configured.')
        with self._mutation_lock:
            workspace_id = payload.get('id')
            preview = self._idle_plugin_chat
            plugin = self._session.plugin_agent_id or preview
            if not plugin and payload.get('context') == 'deepy' and self._deepy_workspace_locked():
                raise DeepyBusy('Workspaces are assigned by Deepy session in dedicated mode. Change the Deepy session to use another workspace.')
            if action in ('delete', 'delete_preview'):
                self.require_workspace_deletable(workspace_id)
                if workspace_id != self.workspace_id:
                    raise ValueError('The selected workspace has changed. Please try again.')
                record = self.workspaces.get(workspace_id)
                details, delete = self._workspace_deletion(record)
                if action == 'delete_preview':
                    return details
                if payload.get('confirmation') != details.get('confirmation'):
                    raise ValueError('Confirm deletion of the linked Deepy session or plugin data. Reopen the deletion dialog.')
            if action in ('select', 'create', 'delete'):
                # An agent generation recording in its own workspace does not hold the gallery shown here.
                running = self.generation_running and not self._state['gen'].get('api_active_queue_task', {}).get('workspace_background')
                if running or (not plugin and (self._threads or self._session.worker_active or self._session.queued_job_count)):
                    raise DeepyBusy('Wait for Deepy and the current generation to finish before changing workspace.')
                self.save_workspace()
            if action == 'create':
                self.workspaces.default_mode = self._deps.get_server_config().get(STORAGE_KEY, 'shared')
                workspace_id = self.workspaces.create(payload.get('name'))
            elif action == 'rename':
                owner = self.workspaces.get(workspace_id).get('deepy_session_id')
                if owner:
                    if payload.get('deepy_session_id') != owner:
                        raise ValueError('Confirm the linked Deepy session before renaming this workspace.')
                    self.control('rename', {'id': owner, 'title': payload.get('name')})
                    return self.workspace_snapshot()
                self.workspaces.rename(workspace_id, payload.get('name'), custom=True)
            elif action == 'delete':
                manager = payload.get('context') == 'manager'
                if record.get('deepy_session_id'):
                    self.control('delete', {'id': record['deepy_session_id'], 'confirmed': True, 'manager': manager})
                    return self.workspace_snapshot()
                if delete:
                    delete()
                workspace_id = self._remove_workspace(workspace_id, manager=manager)
            elif action != 'select':
                raise ValueError('Unknown workspace action.')
            if action != 'rename':
                # Only Deepy's own picker reassigns its conversation, or the loss of its workspace.
                associate = not plugin and (payload.get('context') == 'deepy' or self._session.gallery_workspace_id not in ('', *self.workspaces.records))
                if associate and workspace_id != self.deepy_workspace_id() and not self.workspaces.for_session(self._session.storage_session_id):
                    with self._session.turn_lock:
                        self._session.pending_chat_media[:] = [item for item in self._session.pending_chat_media if item.get('document')]
                self._apply_workspace(workspace_id, associate=associate)
                self._deps.callbacks.emit('save_workspace_choice', self.workspace_id)
                self.publish('gallery', self.gallery_snapshot())
                if not plugin:
                    session_store.schedule_autosave(self._session)
            self.publish_workspaces()
            return self.workspace_snapshot()
