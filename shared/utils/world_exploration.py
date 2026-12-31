# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Interactive exploration of a world of the Worlds gallery, between the explorer (shared.gradio.world_explorer) and the world model. The
gallery opens an Exploration for a world file and queues a task of the world's model with that file as its custom guide and EXPLORE_PROMPT
as its prompt; the task finds the open Exploration and serves its requests until the viewer leaves (or the task is aborted): each move is
generated and its frames handed back to the viewer. An exploration task whose Exploration is gone (the viewer left before the task
started) ends at once.

Requests (next_request): {"keys", "text", "seconds", "steps", "memory", "seq"} for a move (the explorer's menus: the model's own units; seq:
the move's number when the explorer sends moves ahead, None otherwise), {"render": record} for the whole video explored so far, {"save": True}
for the world as explored so far (a new world file), None when the viewer left. Events the model publishes: "ready" (world loaded), "clip"
(frames, fps, stats, and the move's seq), "rendered" (frames, fps, record, moves), "saved" (data: the world file's bytes, moves), "ended".
A model whose explorer sends moves ahead (handler menus "queue_moves") takes the next move as soon as it has published a clip, while that
clip is written for the viewer: each move's request waits for the clip of its own seq."""
import itertools
import os
import queue
import threading
import uuid

EXPLORE_PROMPT = "Explore this World"  # prompt of exploration tasks (with the world file as custom guide)
_open = {}  # world file path -> Exploration waiting for or served by a task
_lock = threading.Lock()


def start_settings(menus):
    """The model settings a world's explorer offers before Explore (handler menus "start_setting": one dropdown definition or a list of
    them), as a list."""
    settings = menus.get("start_setting") or []
    return [settings] if isinstance(settings, dict) else list(settings)


class Exploration:
    def __init__(self, world_path, viewer=None, custom_settings=None):
        self.world_path, self.token = world_path, uuid.uuid4().hex
        self.viewer = viewer
        self.scene = None  # optional paged geometry for a continuous camera in the splat viewer
        self.custom_settings = dict(custom_settings or {})
        self.requests, self._events, self._published = queue.Queue(), [], threading.Condition()
        self.left = threading.Event()
        self.clip_numbers = itertools.count(1)  # move IDs for a serial explorer (its model publishes clips without seq)
        self._next_move, self._moves = 1, {}

    def move(self, keys, text, seconds, steps, memory, seq=None, ordered=False):
        move = {"keys": keys, "text": text, "seconds": seconds, "steps": steps, "memory": memory, "seq": seq}
        if not ordered:
            self.requests.put(move)
            return
        # Concurrent Gradio requests can reach the server in a different order from the key presses.
        with self._published:
            if seq < self._next_move or seq in self._moves:
                raise ValueError(f"Duplicate world move {seq}")
            self._moves[seq] = move
            while self._next_move in self._moves:
                self.requests.put(self._moves.pop(self._next_move))
                self._next_move += 1

    def render(self, record, sample=None):
        """The whole video explored so far (the world's own video, then the moves), to record in the Video gallery or to replay."""
        self.requests.put({"render": record} if sample is None else {"render": record, "sample": sample})

    def save(self, sample=None):
        """The world as explored so far (its own segments, then the moves), as a new world file to explore or continue later."""
        self.requests.put({"save": True} if sample is None else {"save": True, "sample": sample})

    def leave(self):
        self.left.set()
        self.requests.put(None)
        with _lock:
            if _open.get(_key(self.world_path)) is self:
                del _open[_key(self.world_path)]

    def next_request(self, timeout):
        """The next move, None when the viewer left; raises queue.Empty after timeout (the task checks its abort flag)."""
        return self.requests.get(timeout=timeout)

    def publish(self, kind, **data):
        with self._published:
            self._events.append({"type": kind, **data})
            self._published.notify_all()

    def next_event(self, timeout, seq=None, kinds=None):
        """The next event, None after timeout; with seq (a move sent ahead), the clip of that move or an event of no move ("ended" reaches
        every waiter)."""
        def first():
            return next((index for index, event in enumerate(self._events)
                         if (kinds is None or event["type"] in kinds) and (seq is None or event.get("seq") in (None, seq))), None)
        with self._published:
            if not self._published.wait_for(lambda: first() is not None, timeout):
                return None
            index = first()
            return self._events[index] if self._events[index]["type"] == "ended" else self._events.pop(index)


def _key(world_path):
    """Match the API's resolved custom guide even when the gallery path crosses a junction or symlink."""
    return os.path.normcase(os.path.realpath(world_path))


def open_exploration(world_path, viewer=None, custom_settings=None):
    """A new Exploration of a world file (an earlier one of the same file is closed)."""
    with _lock:
        previous = _open.get(_key(world_path))
        exploration = _open[_key(world_path)] = Exploration(world_path, viewer, custom_settings)
    if previous is not None:
        previous.leave()
    return exploration


def exploration_for(world_path):
    with _lock:
        return _open.get(_key(world_path))
