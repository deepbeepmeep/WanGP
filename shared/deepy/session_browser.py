# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Browse saved Prime sessions and copy selected items into the active gallery or draft."""
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import HTTPException, Query
from pydantic import BaseModel

from shared.deepy import documents, session_store
from shared.deepy.config import DEEPY_TYPE_PRIME
from shared.deepy.media_links import restore_media_links
from shared.utils.downloads import register_file_download, registered_download_path
from shared.utils.gallery_sources import GALLERY_SOURCES
from shared.utils.plugins import get_workspace_providers
from shared.utils.workspace_storage import copy_bundle

PAGE_SIZE = 60


class HistoryImport(BaseModel):
    identity: str
    url: str
    destination: Literal['gallery', 'deepy_gallery', 'chat']
    chat_session_id: str
    workspace: str | None


@dataclass
class SavedSession:
    directory: Path
    manifest: dict
    documents: Path | None = None
    workspace_id: str | None = None

    def snapshot(self, replay=False):
        return session_store.read_snapshot(self.directory, self.manifest['id'], DEEPY_TYPE_PRIME, replay=replay, allow_archived=True)

    def roots(self):
        yield self.directory / 'workspace', ''
        if self.documents:
            yield self.documents, 'Project/'


def _plugin_sessions(service, *, group=None, workspace_id=None):
    """Resolve provider entries for each request. Never accept a folder or open an external session from the browser."""
    store = service.workspaces
    if store is None:
        return
    providers = get_workspace_providers()
    with store.lock:
        if workspace_id is not None:
            group = store.records.get(workspace_id, {}).get('workspace_provider')
        provider = providers.get(group)
        if not provider or not provider.history_sessions:
            return
        folders = {}
        for key, record in store.records.items():
            if record.get('workspace_provider') != group or (workspace_id is not None and key != workspace_id):
                continue
            folder = store.media_dir(key)
            if folder and provider.owns_folder(folder):
                folders[folder] = (key, record['name'])
    if not folders:
        return
    # Read the small manifests only. Providers may have several conversations per gallery.
    for entry in provider.history_sessions(tuple(folders)):
        if entry.folder not in folders:
            continue
        directory = entry.directory
        try:
            path = directory / 'session.json'
            context = directory / 'context.json'
            if not path.is_file() or path.resolve() != path or not context.is_file() or context.resolve() != context:
                continue
            manifest = session_store._read_json(path)
        except (OSError, session_store.SessionStoreError):
            continue
        if manifest.get('deepy_type') != DEEPY_TYPE_PRIME or not session_store._SESSION_ID_RE.fullmatch(str(manifest.get('id', ''))):
            continue
        key, name = folders[entry.folder]
        row = dict(id=f"plugin.{key}.{manifest['id']}", title=entry.title or manifest.get('title') or name,
                   workspace_id=key, workspace=name, updated_at=manifest.get('updated_at') or '', owner=provider.app_name)
        if provider.app_path and (not entry.location or entry.location.startswith(('#', '?'))):
            row['url'] = provider.app_path + '/' + entry.location
        yield row, SavedSession(directory, manifest, entry.documents, key)


def _files(root):
    if root.resolve() != root:
        return
    for folder, dirs, names in os.walk(root):
        parent = Path(folder)
        dirs[:] = sorted(name for name in dirs if not name.startswith('.') and parent / name != root / 'sandbox'
                         and (parent / name).resolve() == parent / name)
        for name in sorted(names):
            path = parent / name
            if not name.startswith('.') and path.resolve() == path and path.is_file():
                yield path, path.relative_to(root).as_posix()


def _workspace(service, saved):
    store = service.workspaces
    if store is None:
        return None
    with store.lock:
        if saved.workspace_id:
            return store.get(saved.workspace_id)
        manifest = saved.manifest
        identity = manifest['id']
        owned = store.archived_session_workspace(identity) if manifest.get('archived_at') else store.for_session(identity)
        if owned:
            return owned
        workspace_id = manifest.get('gallery_workspace_id')
        if workspace_id and workspace_id in store.records:
            linked = store.get(workspace_id)
            if not linked.get('deepy_session_id'):
                return linked


def _gallery_paths(workspace):
    for source in GALLERY_SOURCES:
        for path in workspace['gallery'].get(source.files_key, []):
            if isinstance(path, str) and path:
                yield Path(path)


def _belongs_to_session(service, saved, path):
    # A download link from another view is not sufficient to import an item.
    for root, _ in saved.roots():
        if not path.is_relative_to(root):
            continue
        if any(path == candidate for candidate, _ in _files(root)):
            return True
        # A page opened from the PDF preview lives beside its extracted text.
        if path.parent.name == 'scans' and path.match('page_*.jpg') and path.resolve() == path:
            return path.parents[2] == root / documents.EXTRACTS
        return False
    workspace = _workspace(service, saved)
    if workspace and path in _gallery_paths(workspace):
        return True
    _, context, *_ = saved.snapshot()
    if any(row.get('path') and Path(row['path']) == path for row in context.get('media', [])):
        return True
    return any(item.get('path') and Path(item['path']) == path
               for message in context['chat']['transcript'] for item in message.get('attachments', []))


def _import_media(service, body, source, kind):
    # Gradio's main gallery can point elsewhere while Deepy owns a dedicated
    # workspace. The Web app gallery and chat uploads follow Deepy's picker.
    if service.workspaces is None:
        config = service._deps.get_server_config()
    else:
        main = body.destination == 'gallery'
        selected = service.workspace_id if main else service.workspace_snapshot()['deepy_selected']
        if body.workspace != selected:
            raise ValueError('The selected workspace changed. Please select the item again.')
        if not main:
            service.prepare_media_workspace()
        workspace_id = service.workspace_id if main else service.media_workspace_id(body.destination == 'chat')
        config = service.workspace_output_config(workspace_id)
    key = {'image': 'image_save_path', 'audio': 'audio_save_path', '3d': 'mesh_save_path'}.get(kind, 'save_path')
    path, created = copy_bundle(source, config.get(key) or config['save_path'])
    try:
        service.import_media(path, context='gallery' if body.destination == 'gallery' else 'deepy',
                             from_chat=body.destination == 'chat', gallery_only=body.destination != 'chat')
    except Exception:
        for file in reversed(created):
            file.unlink(missing_ok=True)
        raise
    return {'name': Path(path).name}


def _entry(service, path, title):
    if path is None:
        return {'name': title, 'kind': 'file'}
    kind = service.gallery._detect_media_type(str(path))
    if kind == 'any':
        kind = 'upload' if documents.readable(path) else 'file'
    item = {'name': title or path.name, 'kind': kind}
    try:
        download = register_file_download(path, 'application/octet-stream' if kind in ('upload', 'file') else None)
    except OSError:
        return item
    item.update(url=download['url'], size=download['size_bytes'])
    if kind in ('image', 'video', '3d', 'app', 'world'):
        item['thumbnail'] = download['url'] + '/thumbnail'
    return item


def mount_session_browser(app, service):
    def require_prime():
        if service._deps.controller.get_deepy_type() != DEEPY_TYPE_PRIME:
            raise HTTPException(404)

    def require_history():
        require_prime()
        if not service._deps.controller.multi_session_enabled():
            raise ValueError('Saved conversations are disabled.')

    def saved(identity):
        require_history()
        if identity.startswith('plugin.'):
            workspace_id = identity.removeprefix('plugin.').partition('.')[0]
            for row, item in _plugin_sessions(service, workspace_id=workspace_id):
                if row['id'] == identity:
                    return item
            raise ValueError('This plugin conversation is unavailable.')
        directory = session_store._validated_session_dir(identity)
        manifest = session_store._read_json(directory / 'session.json')
        if manifest.get('deepy_type') != DEEPY_TYPE_PRIME:
            raise ValueError('This conversation is unavailable.')
        return SavedSession(directory, manifest)

    @app.get('/deepy_api/history-plugins')
    def plugin_sessions(group: str):
        require_history()
        return sorted((row for row, _ in _plugin_sessions(service, group=group)), key=lambda row: row['updated_at'], reverse=True)

    @app.get('/deepy_api/history-archived')
    def archived():
        require_history()
        return session_store.list_sessions(DEEPY_TYPE_PRIME, archived=True)

    @app.get('/deepy_api/history/{identity}')
    def history(identity: str, view: Literal['conversation', 'media', 'workspace', 'files'] = 'conversation', page: int = Query(0, ge=0)):
        session = saved(identity)
        result = {}
        if view == 'files':
            entries = [(path, prefix + name) for root, prefix in session.roots() for path, name in _files(root)]
        elif view == 'workspace':
            workspace = _workspace(service, session)
            if not workspace:
                raise ValueError('This conversation has no available gallery workspace.')
            result['workspace'] = workspace['name']
            entries = [(path, '') for path in _gallery_paths(workspace)]
        else:
            _, context, commands, _, _ = session.snapshot(replay=view == 'conversation')
            media = context.get('media', [])
            if view == 'conversation':
                restore_media_links(context['chat']['transcript'], commands, media, preview=True)
                return {'events': [command['event'] for command in commands]}
            entries = [(Path(row['path']) if row.get('path') else None, row.get('filename', ''))
                       for row in media if row.get('source') != 'workspace']
        first = page * PAGE_SIZE
        result.update(page=page, total=len(entries), pages=(len(entries) + PAGE_SIZE - 1) // PAGE_SIZE,
                      items=[_entry(service, path, title) for path, title in entries[first:first + PAGE_SIZE]])
        return result

    @app.post('/deepy_api/history-import')
    def import_item(body: HistoryImport):
        source_session = saved(body.identity)
        registered = registered_download_path(body.url)
        if not registered or not Path(registered).is_file():
            raise HTTPException(404, 'This file is unavailable.')
        source = Path(registered)
        if not _belongs_to_session(service, source_session, source):
            raise ValueError('This item is no longer available in the selected session.')
        kind = service.gallery._detect_media_type(registered)
        with service._mutation_lock:
            service.require_restored()
            session = service._session
            if session.chat_session_id != body.chat_session_id or (body.destination == 'chat' and (service._idle_plugin_chat or session.plugin_agent_id)):
                raise ValueError('The current Deepy conversation changed. Please select the item again.')
            if kind != 'any':
                return _import_media(service, body, source, kind)
            if body.destination != 'chat':
                raise ValueError('Only media can be added to the gallery.')
            epoch = session.chat_epoch
        # Extraction may write PDF pages. Never run it in the source session.
        if source.stat().st_size > documents.MAX_BYTES:
            raise ValueError('Attachments must be 50 MB or smaller.')
        with TemporaryDirectory(prefix='deepy-document-') as folder:
            staged = Path(folder) / source.name
            shutil.copyfile(source, staged)
            service.import_document(staged, epoch)
        return {'name': source.name}

    @app.get('/deepy_api/history-preview')
    def preview(url: str, identity: str = ''):
        require_prime()
        registered = registered_download_path(url)
        if not registered or not Path(registered).is_file():
            raise HTTPException(404, 'This file is unavailable.')
        path = Path(registered)
        kind = service.gallery._detect_media_type(registered)
        if kind == 'any':
            source = documents.readable(path)
            if source is None:
                return {'download_only': True}
            with source.open('r', encoding='utf-8-sig', errors='replace') as stream:
                text = stream.read(200001)
            result = {'text': text[:200000], 'truncated': len(text) > 200000}
            if path.suffix.lower() == '.pdf':
                scans = source.parent / 'scans'
                result['scans'] = [register_file_download(image) for image in sorted(scans.glob('page_*.jpg'))
                                   if image.is_file() and image.resolve() == image]
            return result
        settings = service._workspace_settings(registered) if service.workspaces else None
        if identity and not settings:
            # A copied output may no longer be beside the original's metadata file.
            _, context, *_ = saved(identity).snapshot()
            settings = next((row.get('settings') for row in context.get('media', []) if Path(row['path']) == path), None)
        return {'html': service._deps.callbacks.emit_first('format_media_info', registered, settings)}
