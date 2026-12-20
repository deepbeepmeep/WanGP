# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Persistent agent contexts over the shared workspace and queue contracts."""
import hashlib
import inspect
import json
import re
import threading
import uuid
import weakref
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

from shared.mcp.config import agent_workspace_mode
from shared.utils.config_store import read_config, write_config
from shared.utils.media_settings import MediaSettingsCache
from shared.utils.workspace_storage import OUTPUT_KEYS, background_workspace, execution_workspace, output_config, register_host
from shared.utils.workspaces import WorkspaceStore, capture_gallery, load_gallery

VISIBILITY_KEY, VISIBILITY_MODES = 'mcp_workspace_visibility', ('own', 'own_and_user', 'all')
SCOPED_TOOLS = {'wangp_generate', 'wangp_validate', 'wangp_postprocess', 'wangp_toolbox', 'wangp_list_gallery', 'wangp_io', 'wangp_session', 'wangp_plugins'}


def _client_identity(request):
    """A stable thread or agent UUID identifies a logical client across transports and software updates."""
    params = request.session.client_params
    if params is None:
        return None
    meta = request.meta
    headers = request.request.headers if request.request is not None else {}
    thread = getattr(meta, 'threadId', None)
    agent = getattr(meta, 'agentId', None) or headers.get('x-wangp-agent-id')
    project = getattr(meta, 'projectId', None) or headers.get('x-wangp-project-id')
    if any(value is not None and not isinstance(value, str) for value in (thread, agent, project)):
        return None
    # Never merge sessions on the basis of an application name, project path or local counter alone.
    scope = [params.clientInfo.name, project]
    persistent = False
    for value in (thread, agent):
        if value:
            try:
                identifier = uuid.UUID(value)
            except ValueError:
                pass
            else:
                persistent |= identifier.version in (4, 7)
                value = identifier.hex
        scope.append(value)
    if not persistent:
        return None
    return hashlib.sha256(json.dumps(scope, separators=(',', ':')).encode()).hexdigest()


class StandaloneWorkspaceHost:
    def __init__(self, session, store, config):
        self._state, self.workspaces, self.config = session._state, store, config
        self._mutation_lock = self._execution_lock = store.lock
        self.workspace_id = None
        self._session = session
        runtime = session._ensure_runtime()
        self._workspace_settings = MediaSettingsCache(lambda path: runtime.module.get_settings_from_file(self._state, path, False, False, False)[0])
        register_host(self)

    def require_idle(self):
        if self._session._active_job is not None and not self._session._active_job.done:
            raise ValueError('This action records media in the agent workspace, which waits for the running job of this agent_context. Retry after it finishes (wangp_session wait_jobs); inspection, gallery reads and IO are not blocked.')

    background_agents = False  # each context has its own gallery, which no user views

    def save_workspace(self):
        if self.workspace_id:
            self.workspaces.save(self.workspace_id, capture_gallery(self._state['gen']))

    def activate_workspace(self, workspace_id, *, execution=False):
        with self._mutation_lock:
            if not execution:
                self.require_idle()
            if self.workspace_id != workspace_id:
                self.save_workspace()
            # Another context can explicitly attach to this same collection.
            # Refresh at each operation boundary rather than overwriting its work
            # with this context's older in-memory gallery.
            self._state['gen'].update(load_gallery(self.workspaces.get(workspace_id), self._workspace_settings))
            self.workspace_id = workspace_id

    def deepy_workspace_id(self):
        return self._session._workspace_id

    def read_workspace_gallery(self, workspace_id):
        if self.workspace_id == workspace_id and self._session._active_job is not None and not self._session._active_job.done:
            return self._state['gen']
        return load_gallery(self.workspaces.get(workspace_id), self._workspace_settings)


class AgentWorkspaces:
    def __init__(self, server, session, config, *, host=None, allow_read=False, http=False):
        self.server, self.base_session, self.config = server, session, config
        self.host, self.allow_read, self.http = host, allow_read, http
        self.store = host.workspaces if host else WorkspaceStore(session._root / (config.get('workspaces_dir') or 'workspaces'), config.get('workspace_storage_mode', 'shared'))
        # A standalone --output-dir already fixes the destination for this server.
        self.automatic = agent_workspace_mode(config) == 'per_agent' and session._output_dir is None
        self.contexts = {}
        self.shared = None
        self.versions = {}
        self.connections = weakref.WeakKeyDictionary()
        # Only automatic, agent-owned galleries participate. Titles and folders may change.
        with self.store.lock:
            self.assignments = {item['mcp_identity']: item['id'] for item in self.store.records.values()
                                if item.get('mcp_identity') and item.get('mcp_agent_id')}
        self._transport = ContextVar('workspace_transport', default=None)
        self.lock = threading.RLock()
        self.records_root = self.store.root / '.agents'
        self.records_root.mkdir(exist_ok=True)

    def _assignment(self, create):
        try:
            request = self.server.get_context().request_context
        except ValueError:
            request = None
        # One connection can carry several threads. Look up the current call before falling back to the connection.
        key = _client_identity(request) if request is not None else None
        if key:
            workspace = self.store.records.get(self.assignments.get(key))
            if workspace is not None:
                return self.bind({'id': workspace['mcp_agent_id'], 'workspace_id': workspace['id']})
            if create:
                return self.create(mcp_identity=key)
            return None
        connection = request.session if request is not None else None
        record = self.connections.get(connection) if connection is not None else None
        if record is not None and record['workspace_id'] in self.store.records:
            return self.bind(record)
        if create:
            record = self.create()
            if connection is not None:
                self.connections[connection] = record
            return record

    def bind(self, record):
        connection = self._transport.get()
        if self.host and record is not None and connection is not None:
            self.host.mcp_workspace(connection, record['workspace_id'])
        return record

    def visibility(self):
        mode = (self.host._deps.get_server_config() if self.host else self.config).get(VISIBILITY_KEY, 'own_and_user')
        if mode not in VISIBILITY_MODES:
            raise ValueError('Invalid MCP workspace visibility.')
        return mode

    def visible(self, workspace, record):
        """Agents see their own workspaces, the user's ordinary ones unless restricted, and Deepy conversations or other agents' workspaces only when allowed."""
        mode = self.visibility()
        if record is not None and workspace['id'] == record['workspace_id'] or record is not None and workspace.get('mcp_agent_id') == record['id']:
            return True
        return mode == 'all' or mode == 'own_and_user' and not any(workspace.get(key) for key in ('mcp_agent_id', 'deepy_session_id', 'workspace_provider'))

    def viewed_workspace(self, record):
        """The workspace shown in WanGP when this agent may see it: selected_only reads the user's selection there."""
        workspace = self.store.get(self.host.workspace_id)
        return workspace if self.visible(workspace, record) else None

    def _require_workspace_output(self):
        if self.base_session._output_dir is not None:
            raise ValueError('Explicit --output-dir cannot be combined with an agent workspace. Restart without the override.')

    def create(self, name='MCP Agent', workspace_id=None, storage_mode=None, icon=None, *, mcp_identity=None):
        self._require_workspace_output()
        identity = uuid.uuid4().hex
        if name == 'MCP Agent':
            name += ' ' + identity[:6]
        with self.lock:
            if workspace_id is None:
                # The web UI shares this store. Keep its default for user-created workspaces.
                mode = 'dedicated' if storage_mode is None else storage_mode
                workspace_id = self.store.create(name, mcp_agent_id=identity, mcp_identity=mcp_identity, storage_mode=mode, icon=icon)
            else:
                self.store.get(workspace_id)
            record = {'id': identity, 'workspace_id': workspace_id}
            write_config(record, self.records_root / (identity + '.json'))
            if mcp_identity:
                self.assignments[mcp_identity] = workspace_id
            if self.host:
                self.host.publish_workspaces()
            return self.bind(record)

    def resolve(self, identity=None, *, create=True):
        with self.lock:
            if not identity:
                if self.automatic:
                    return self._assignment(create)
                if self.shared is not None and self.shared['workspace_id'] not in self.store.records:
                    self.shared = None
                if self.host is not None and self.shared is None and create:
                    # Shared agents keep the workspace shown when they first connected, whatever the user views later.
                    self.shared = self.create(workspace_id=self.host.workspace_id)
                return self.bind(self.shared)
            if not isinstance(identity, str) or re.fullmatch(r'[0-9a-f]{32}', identity) is None:
                raise ValueError('Invalid agent_context. Use wangp_workspace to create or resume a context.')
            path = self.records_root / (identity + '.json')
            if not path.is_file():
                raise ValueError('Unknown agent_context. Query workspaces or create a new context.')
            record = read_config(path)
            self.store.get(record['workspace_id'])
            return self.bind(record)

    def describe(self, record):
        workspace = self.store.get(record['workspace_id'])
        if workspace.get('mcp_identity') and workspace.get('mcp_agent_id') == record['id'] and self.automatic:
            resume = "The original thread or agent automatically resumes this workspace. Pass agent_context to use it from another thread."
        else:
            resume = "Pass agent_context on later calls to resume this context or to run several agents over one connection."
        result = {'agent_context': record['id'], 'workspace_id': workspace['id'], 'name': workspace['name'], 'storage_mode': workspace.get('storage_mode', 'shared'),
                  'next': resume + " Media you create goes here without changing the user's view. To work in another workspace the user names, attach to it and use that agent_context."}
        if workspace.get('icon'):
            result['icon'] = workspace['icon']
        result['folders'] = {f'@{alias}': str(root) for alias, root in self.runtime(record)[2]._wangp_file_policy.mounts}
        if record is self.shared:
            result['assignment'] = ('shared: every agent calling without agent_context uses this context, bound to the workspace shown in WanGP when the first agent connected. '
                                    'Use action=create for a workspace of your own, or attach to the one the user names.')
        return result

    def runtime(self, record):
        from shared.api import WanGPSession
        from shared.deepy.engine import AssistantSessionState
        from shared.deepy.filesystem import build_file_access_policy
        from shared.deepy.prime_filesystem import build_prime_policy
        from .server import build_server_for_session, _build_default_toolbox

        with self.lock:
            identity, workspace_id = record['id'], record['workspace_id']
            cached = self.contexts.get(identity)
            workspace = self.store.get(workspace_id)
            version = (workspace.get('storage_mode', 'shared'), workspace.get('folder'))
            if cached is not None and self.versions[identity] == version:
                return cached
            if cached is not None:
                cached[2]._wangp_pages.close()
            base = self.base_session
            self._require_workspace_output()
            session = WanGPSession(root=base._root, config_path=base._config_path, cli_args=base._cli_args, webui_state=base._state if self.host else None, webui_append=bool(self.host), console_output=False, console_isatty=False)
            session._workspace_id, session._agent_context = workspace_id, identity
            host = self.host or StandaloneWorkspaceHost(session, self.store, self.config)
            if self.host:
                session._gradio_webui_context = {'load_queue': self.host.load_inline_queue}
                session._selection_source = lambda: self.viewed_workspace(record)
            config = output_config(self.config, binding=(host, workspace_id))
            # External MCP keeps its own grants; Deepy's selected folders and
            # filesystem mode must not broaden a connected agent's permissions.
            paths = {key: str((base._root / (config.get(key) or config.get('save_path') or 'outputs')).resolve()) for key in OUTPUT_KEYS}
            policy = build_file_access_policy(paths, unrestricted_read=self.allow_read)
            documents = self.store.root / '.agents' / identity / 'documents'
            policy = build_prime_policy(policy, documents)
            toolbox = _build_default_toolbox(session, AssistantSessionState(), native_inspection=True, client_id_prefix="ai_mcp")
            toolbox.workspace_id = workspace_id
            inner = build_server_for_session(session, toolbox=toolbox, file_access_policy=policy, api_version='2.1', http_media_transfer=self.http, allow_async=True)
            if cached is not None:
                # A storage conversion changes IO scopes, but completed jobs
                # remain queryable through their original operation records.
                inner._wangp_jobs._jobs = cached[2]._wangp_jobs._jobs
                inner._wangp_jobs._owner = cached[2]._wangp_jobs._owner
            cached = (session, host, inner)
            self.contexts[identity] = cached
            self.versions[identity] = version
            return cached

    @staticmethod
    def visible_action(name, arguments):
        if name != 'wangp_toolbox' or arguments.get('action') is None or arguments.get('arguments') is None:
            return False
        action = arguments['action']
        if action in ('media_settings', 'inspect_media', 'inspect_video', 'view_media', 'check_lip_sync', 'detect_video_cuts', 'plan_video_windows', 'check_video_edit'):
            return False
        return action != 'inspect_audio' or bool(arguments['arguments'].get('preview'))

    def invoke(self, name, arguments, record):
        session, host, inner = self.runtime(record)
        workspace_id, call = record['workspace_id'], inner._tool_manager.get_tool(name).fn
        if name == 'wangp_toolbox' and arguments.get('wait') is False and self.visible_action(name, arguments):
            # The job thread records its media under the same workspace scope as a waited call.
            job = inner._wangp_jobs.start_tool(arguments['action'], lambda: self.invoke(name, {**arguments, 'wait': True}, record))
            return inner._tool_manager.get_tool('wangp_session').fn(action='get_job', arguments={'job_id': job.job_id})
        if not self.visible_action(name, arguments):
            with execution_workspace(host, workspace_id):
                return call(**arguments)
        if host.background_agents:
            with background_workspace(host, workspace_id):
                return call(**arguments)
        with host._mutation_lock:
            host.activate_workspace(workspace_id)
            with execution_workspace(host, workspace_id):
                result = call(**arguments)
                host.save_workspace()
                return result

    def transfer_store(self, token):
        # The untrusted routing suffix selects a context; that context then verifies
        # the grant, scope, expiry and exact file through its normal API.
        identity = token.partition('.')[2]
        if not identity:
            return self.server._wangp_file_store
        context = self.resolve(identity)
        return self.runtime(context)[2]._wangp_file_store

    def install(self):
        from .server import _in_thread

        router = self
        if self.host:
            # FastMCP runs one lifespan per session, including idle time between requests.
            previous = self.server._mcp_server.lifespan

            @asynccontextmanager
            async def lifespan(server):
                async with previous(server) as context:
                    connection = object()
                    token = self._transport.set(connection)
                    try:
                        yield context
                    finally:
                        self._transport.reset(token)
                        self.host.mcp_workspace(connection)

            self.server._mcp_server.lifespan = lifespan
        originals = {tool.name: tool for tool in self.server._tool_manager.list_tools() if tool.name in SCOPED_TOOLS}
        for name, tool in originals.items():
            def make_proxy(name, tool):
                def invoke(**kwargs):
                    identity = kwargs.pop('agent_context', None)
                    record = router.resolve(identity)
                    if record is None:
                        return tool.fn(**kwargs)
                    return router.invoke(name, kwargs, record)
                invoke.__name__ = name
                proxy = _in_thread(invoke)
                signature = inspect.signature(tool.fn)
                proxy.__signature__ = signature.replace(parameters=[*signature.parameters.values(), inspect.Parameter('agent_context', inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | None)])
                proxy.__name__ = name
                return proxy
            self.server._tool_manager.remove_tool(name)
            self.server.add_tool(make_proxy(name, tool), name=name, description=tool.description + ' Optional agent_context resumes an assigned workspace; obtain it with wangp_workspace. Shared-user workspace and queue permissions apply.')
            proxy_tool = self.server._tool_manager.get_tool(name)
            proxy_tool.parameters = {**tool.parameters, 'properties': {**tool.parameters['properties'], 'agent_context': {'type': 'string', 'description': 'Context returned by wangp_workspace; reuse after reconnecting or for separate logical agents.'}}}
            proxy_tool.fn_metadata.arg_model.model_config['extra'] = 'forbid'
            proxy_tool.fn_metadata.arg_model.model_rebuild(force=True)

        @self.server.tool()
        def wangp_workspace(action: Literal['current', 'list', 'create', 'attach', 'set_icon'] = 'current', name: str = 'MCP Agent', workspace_id: str | None = None, agent_context: str | None = None, query: str = '', limit: int = 50, offset: int = 0, storage_mode: Literal['shared', 'dedicated'] | None = None, icon: str | None = None) -> dict[str, Any]:
            """Use current to check your assignment and list to find workspaces you may use. Per-agent mode resumes a stable thread or agent UUID across restarts. Other assignments last for the connection unless you pass agent_context. Use create for an independent context with an optional single emoji icon. New agent workspaces have a dedicated media folder by default. Pass storage_mode="shared" to use common output folders. Use set_icon with the owning agent_context to change its icon or pass an empty string to reset it. Use attach to create a context for an existing workspace_id. Pass the returned agent_context on media, IO, job and session calls, especially after reconnecting or when multiplexing agents. Workspace visibility follows the user's configuration."""
            if icon is not None and action not in ('create', 'set_icon'):
                raise ValueError('icon applies to create or set_icon.')
            if action == 'list':
                if not 1 <= limit <= 200 or offset < 0:
                    raise ValueError('limit must be 1..200 and offset non-negative.')
                caller = router.resolve(agent_context, create=False)
                records = [item for item in router.store.catalog() if query.casefold() in item['name'].casefold() and router.visible(item, caller)]
                page = [{**item, 'storage_mode': item.get('storage_mode', 'shared'), 'owner_kind': 'deepy_session' if item.get('deepy_session_id') else 'mcp_agent' if item.get('mcp_agent_id') else 'plugin' if item.get('workspace_provider') else 'manual'} for item in records[offset:offset + limit]]
                return {'workspaces': page, 'total': len(records), 'next_offset': offset + limit if offset + limit < len(records) else None, 'visibility': router.visibility()}
            if action in ('create', 'attach'):
                if action == 'attach' and not workspace_id:
                    raise ValueError('attach requires workspace_id from action=list.')
                if action == 'attach' and not router.visible(router.store.get(workspace_id), router.resolve(agent_context, create=False)):
                    raise ValueError('Unknown workspace_id, or a workspace agents may not use (Configuration > Agents > Workspaces Agents Can See).')
                if action == 'create' and workspace_id:
                    raise ValueError('Use attach to select an existing workspace.')
                if action == 'attach' and storage_mode:
                    raise ValueError('storage_mode applies to create; an attached workspace keeps its own storage.')
                record = router.create(name, workspace_id, storage_mode, icon)
            elif action == 'set_icon':
                if icon is None or workspace_id is not None:
                    raise ValueError('Pass icon and the owning agent_context to set_icon. Use an empty string to reset the icon.')
                record = router.resolve(agent_context, create=False)
                if record is None or router.store.get(record['workspace_id']).get('mcp_agent_id') != record['id']:
                    raise ValueError('Only the agent_context that owns the workspace can change its icon.')
                if router.store.set_icon(record['workspace_id'], icon) and router.host:
                    router.host.publish_workspaces()
            elif action == 'current':
                record = router.resolve(agent_context)
                if record is None:
                    hint = ('Restart without --output-dir to use agent workspaces.' if router.base_session._output_dir is not None
                            else 'Use action=create or action=attach to assign a workspace.')
                    return {'assignment': 'shared', 'automatic': router.automatic, 'next': hint}
            else:
                raise ValueError('action must be current, list, create, attach or set_icon.')
            return router.describe(record)
        self.server._wangp_agents = self
        if self.automatic:
            self.server.settings.stateless_http = False
        return self.server
