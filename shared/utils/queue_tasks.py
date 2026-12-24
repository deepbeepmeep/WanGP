# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The queue saved task by task (configuration CONFIG_KEY).

Each task is saved once, when it joins the queue, as a queue file of its own (the format of queue.zip, holding this task alone), and its
file is deleted once the task has been processed or has left the queue: the folder only holds the tasks still pending. The order of the
file numbers is the order of the queue, so the next start after a crash or a forced stop reloads the pending tasks in that order.

Files are numbered STEP apart: a task moved in the queue, or put before others, takes a free number between its new neighbours and only
its own file is renamed (or saved, for a new task). Tasks put in the same place again and again (Deepy's priority tasks, each after the one
before) halve the room there each time: about every twentieth one, the tasks around that place take new numbers, never the whole queue.
Adding a task costs the saving of that task alone, a processed task a deletion. After a generation error the pending tasks keep their files
for the next start (keep_pending)."""
import bisect
import os
import threading
import uuid
from pathlib import Path

CONFIG_KEY = "save_queue_step_by_step"
FOLDER = "queue_tasks"
STEP = 1_000_000
DIGITS = 12  # file numbers up to 999,999,999,999: 999,999 tasks STEP apart (the numbers start again from STEP once the queue is empty)
_MOVING = ".moving"  # a file on its way to another number: <number>.<tag>.moving, a name no other file has


def _number(path):
    first = path.name.split(".", 1)[0]
    return int(first) if first.isdigit() and path.name.endswith((".zip", _MOVING)) else None


def _kept(numbers):
    """The indexes of a longest strictly increasing run of the (index, number) pairs: the files that keep their numbers."""
    tails, tail_numbers, parents = [], [], []
    for position, (_, number) in enumerate(numbers):
        slot = bisect.bisect_left(tail_numbers, number)
        parents.append(tails[slot - 1] if slot else None)
        if slot == len(tails):
            tails.append(position)
            tail_numbers.append(number)
        else:
            tails[slot], tail_numbers[slot] = position, number
    kept, position = set(), tails[-1] if tails else None
    while position is not None:
        kept.add(numbers[position][0])
        position = parents[position]
    return kept


def _targets(numbers, kept, floor=0):
    """The number of each task: its own for a kept one, else free numbers spread between the kept ones around it (STEP apart after the
    last, above floor before the first). A run of tasks with no number left between its kept neighbours takes them in, one on each side at a
    time, until it has room: only that run is numbered again. None when the whole queue has no room."""
    kept = set(kept)
    while True:
        targets = [numbers[index] if index in kept else None for index in range(len(numbers))]
        crowded = _spread(targets, floor)
        if crowded is None:
            return targets
        neighbours = {max((index for index in kept if index < crowded), default=None), min((index for index in kept if index > crowded), default=None)} - {None}
        if not neighbours:
            return None
        kept -= neighbours


def _spread(targets, floor):
    """The runs of None in targets filled in place with numbers between their neighbours; the start of the first run without room, else None."""
    start = 0
    while start < len(targets):
        if targets[start] is not None:
            start += 1
            continue
        end = next((index for index in range(start, len(targets)) if targets[index] is not None), len(targets))
        low, count = targets[start - 1] if start else floor, end - start
        if end == len(targets):
            targets[start:end] = [low + STEP * (place + 1) for place in range(count)]
        elif targets[end] - low <= count:
            return start
        else:
            targets[start:end] = [low + (targets[end] - low) * (place + 1) // (count + 1) for place in range(count)]
        start = end
    return None


class QueueTasks:
    def __init__(self, folder, save, enabled):
        """save(task, path) -> bool writes a queue file holding the task alone; enabled() says whether the configuration asks for it."""
        self.folder, self.save, self.enabled = Path(folder), save, enabled
        self.lock = threading.Lock()
        self.saved = {}  # id(task) -> (task, the params it was saved with, its file): the task is held, so its id stays its own
        self.active = False  # the folder follows the queue (the option was on at the last sync)
        self.floor = 0  # the highest number of the files kept for the next start (keep_pending): the tasks of the queue go after them

    def _path(self, number):
        return self.folder / f"{number:0{DIGITS}d}.zip"

    def paths(self):
        """The task files in queue order (a move cut by a crash leaves a file under its temporary name: it is kept)."""
        if not self.folder.is_dir():
            return []
        files = [path for path in self.folder.iterdir() if _number(path) is not None]
        return sorted(files, key=lambda path: (_number(path), path.name.endswith(_MOVING), path.name))

    def load(self, parse):
        """The tasks of the folder in queue order, each kept as saved with its file (parse(path) -> (tasks, error), a queue file reader).
        Returns (tasks, errors): a file that cannot be read is renamed .unreadable, out of the queue, and named in the errors. The files keep
        their names, except those a crash left under a temporary name or with a number already taken."""
        tasks, errors = [], []
        with self.lock:
            for temporary in self.folder.glob("*.tmp") if self.folder.is_dir() else []:
                temporary.unlink(missing_ok=True)  # a save cut by a crash
            self.saved.clear()
            for path in self.paths():
                loaded, error = parse(str(path))
                if error or len(loaded) != 1:
                    path.replace(path.with_name(path.name + ".unreadable"))
                    errors.append(f"{path.name}: {error or f'{len(loaded)} tasks instead of one'}")
                    continue
                tasks.append(loaded[0])
                self.saved[id(loaded[0])] = (loaded[0], loaded[0].get("params"), path)
            self.floor = 0
            self._place(tasks)
            self.active = True
        return tasks, errors

    def keep_pending(self, tasks):
        """The queue dropped by a generation error: the files of these tasks (those still pending) stay for the next start, out of the queue;
        the others (the failed task) go with the next sync, and the tasks queued from now on are numbered after the kept files."""
        with self.lock:
            for task in tasks:
                entry = self.saved.pop(id(task), None)
                if entry is not None:
                    self.floor = max(self.floor, _number(entry[2]))

    def sync(self, queue):
        """The folder made to hold the tasks of the queue (its running task first), in its order: a task new to the queue, or edited since it was
        saved, is saved; the file of a task gone from the queue is deleted; a task out of place (moved, or a file left by a crash) takes a free
        number between its neighbours. Nothing while the option is off, except emptying the folder once when it is turned off."""
        with self.lock:
            if not self.enabled():
                if self.active:
                    self.active = False
                    self._clear()
                return
            if not self.active:  # the first sync without a reload (a task queued before the page reloaded the queue): earlier files are not overwritten, the queue goes after them
                self.floor = max([self.floor] + [_number(path) for path in self.paths()])
            self.active = True
            tasks = [task for task in queue if isinstance(task, dict) and task.get("id") is not None]
            present = {id(task) for task in tasks}
            for key in [key for key in self.saved if key not in present]:
                self.saved.pop(key)[2].unlink(missing_ok=True)
            targets = self._place(tasks)
            for task, number in zip(tasks, targets):
                entry = self.saved.get(id(task))
                if entry is None or entry[1] is not task.get("params"):  # new, or its settings replaced (an edited task)
                    self._save(task, number)

    def _place(self, tasks):
        """The number of each task in queue order; the saved files out of place renamed to theirs, through names no other file has."""
        numbers = [_number(self.saved[id(task)][2]) if id(task) in self.saved else None for task in tasks]
        files = [(index, number) for index, (task, number) in enumerate(zip(tasks, numbers)) if number is not None and self.saved[id(task)][2].suffix == ".zip"]
        targets = _targets(numbers, _kept(files), self.floor)
        if targets is None:  # no room in the whole queue: every file numbered again, STEP apart
            targets = [self.floor + STEP * (index + 1) for index in range(len(tasks))]
        moves = [(task, target) for task, target in zip(tasks, targets) if id(task) in self.saved and self.saved[id(task)][2] != self._path(target)]
        tag = uuid.uuid4().hex[:8]
        for task, target in moves:
            entry = self.saved[id(task)]
            temporary = self.folder / f"{target:0{DIGITS}d}.{tag}{_MOVING}"
            entry[2].replace(temporary)
            self.saved[id(task)] = (*entry[:2], temporary)
        for task, target in moves:
            entry = self.saved[id(task)]
            entry[2].replace(self._path(target))
            self.saved[id(task)] = (*entry[:2], self._path(target))
        return targets

    def _save(self, task, number):
        self.folder.mkdir(parents=True, exist_ok=True)
        path, params = self._path(number), task.get("params")
        temporary = path.with_suffix(".tmp")
        if not self.save(task, str(temporary)):
            temporary.unlink(missing_ok=True)
            return
        with open(temporary, "rb+") as file:  # on disk before it takes the file's name: a crash leaves the old file or the new one
            os.fsync(file.fileno())
        temporary.replace(path)
        self.saved[id(task)] = (task, params, path)

    def _clear(self):
        self.saved.clear()
        self.floor = 0
        for path in self.paths() + (list(self.folder.glob("*.tmp")) if self.folder.is_dir() else []):
            path.unlink(missing_ok=True)
