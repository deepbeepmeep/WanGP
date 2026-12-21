# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Provider conversations kept in memory with the Deepy conversation that owns them."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .base import RemoteBackend
from .config import normalize_llm_config


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).digest()


def history_signature(messages, count):
    # A rewind followed by a retake can give the same number of messages with different content.
    # Include hidden runtime updates and the tool call/result pairing, but no UI metadata.
    return _digest([(m.get("role"), m.get("model_content", m.get("content")), m.get("tool_calls"), m.get("tool_call_id"))
                    for m in messages[:count]])


@dataclass
class RemoteConversations:
    backends: dict[str, RemoteBackend] = field(default_factory=dict)
    seen: dict[str, int] = field(default_factory=dict)
    settings: dict[str, bytes] = field(default_factory=dict)
    history: dict[str, bytes] = field(default_factory=dict)

    def select(self, engine, config, session, instructions, tools):
        profile = normalize_llm_config(config)["profiles"][engine]
        profile.pop("model_catalog", None)  # refreshing available choices does not change the selected model
        signature = _digest((profile, instructions, tools, session.plugin_deferred_tools, session.gallery_workspace_id))
        backend = self.backends.get(engine)
        if backend is not None:
            count = self.seen.get(engine, 0)
            can_resume = getattr(backend, "can_resume", None)
            if (self.settings.get(engine, signature) != signature or count > len(session.messages)
                    or count and (self.history.get(engine) != history_signature(session.messages, count)
                                  or can_resume is not None and not can_resume())):
                self.discard(engine)
                backend = None
        self.settings[engine] = signature
        return backend

    def accepted(self, engine, messages):
        self.seen[engine] = len(messages)
        self.history[engine] = history_signature(messages, len(messages))

    def park(self):
        for backend in self.backends.values():
            park = getattr(backend, "park", None)
            if park is not None:
                park()

    def discard(self, engine):
        self.seen.pop(engine, None)
        self.history.pop(engine, None)
        self.settings.pop(engine, None)
        backend = self.backends.pop(engine, None)
        if backend is not None:
            backend.close()

    def close(self):
        for engine in list(self.backends):
            self.discard(engine)
