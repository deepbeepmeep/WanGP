# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Match Deepy prompt boundaries to the performed transcript of one conversation."""
from threading import RLock


def _prefixes(rows):
    # Process-local fingerprints. Include the whole prefix, so an insert,
    # retake or cut invalidates later marks even if their last card survives.
    prefix = 0
    yield prefix
    for row in rows:
        prefix = _extend(prefix, row)
        yield prefix


def _extend(prefix, row):
    return hash((prefix, row["id"], row["role"], row.get("name"), row.get("text"),
                 row.get("line_number"), row.get("heard"), row.get("story_change") or None))


def playback_state(rows, through, start=0, *, limit=None):
    """The same numbered cut as a live interruption, plus the surviving part of the batch."""
    last = next((e for e in reversed(rows) if e.get("line_number")), None)
    completed = next((e["line_number"] for e in reversed(rows) if e.get("line_number") and "heard" not in e), 0)
    state = {"last_completed_line": completed, "discard_through": through}
    if last and "heard" in last:
        state.update(partial_line=last["line_number"], speaker=last["name"], heard=last["heard"])
    first = (last["line_number"] if last else 0) + 1
    if first <= through:
        state["discard_from"] = first
    retained = []
    for row in reversed(rows[start:]):
        item = {"role": row["role"], "speaker": row.get("name"), "text": row.get("heard", row.get("text", ""))}
        if limit is not None:
            limit -= len(item["text"]) + len(item["speaker"] or "") + 64
            if limit < 0:
                break
        if row.get("line_number"):
            item["line_number"] = row["line_number"]
        retained.append(item)
    state["retained"] = retained[::-1]
    return state


class Checkpoints:
    """One active cast or play. A handle never points partway through tool JSON."""

    def __init__(self, conversation, directory, engine):
        self.conversation, self.directory, self.engine = conversation, directory, engine
        self.lock = RLock()
        self.marks = {}
        self.prefixes = [0]
        self.ids = {}
        self.through = 0

    def clear(self):
        with self.lock:
            for _, mark in self.marks.values():
                mark.release()
            self.marks.clear()

    def append(self, entry):
        with self.lock:
            self.ids[entry["id"]] = len(self.prefixes) - 1
            self.prefixes.append(_extend(self.prefixes[-1], entry))
            self.through = max(self.through, entry.get("line_number", 0), entry.get("avatar_through", 0))

    def cut(self, entry, keep, transcript):
        with self.lock:
            offset = self.ids.get(entry["id"])
            if offset is None:
                return
            # A user without a browser cursor can already be in the transcript
            # when the speaker reports the estimated cut. Keep that input.
            pending = [row for row in transcript if row["role"] != "avatar" and self.ids.get(row["id"], -1) > offset]
            self._trim(offset)
            if keep:
                self.append(entry)
            for row in pending:
                self.append(row)

    def _trim(self, offset):
        for index in list(self.marks):
            if index > offset:
                self.marks.pop(index)[1].release()
        del self.prefixes[offset + 1:]
        self.ids = {key: i for key, i in self.ids.items() if i < offset}

    def sync(self, rows):
        with self.lock:
            self.prefixes = list(_prefixes(rows))
            self.ids = {row["id"]: i for i, row in enumerate(rows)}
            for index, (prefix, mark) in list(self.marks.items()):
                if index >= len(self.prefixes) or self.prefixes[index] != prefix:
                    self.marks.pop(index)
                    mark.release()

    def receiver(self):
        """Bind to the transcript at dispatch, even if a director intervenes during prefill."""
        with self.lock:
            index, prefix = len(self.prefixes) - 1, self.prefixes[-1]

        def remember(mark):
            with self.lock:
                if index >= len(self.prefixes) or prefix != self.prefixes[index]:
                    mark.release()
                    return
                old = self.marks.get(index)
                self.marks[index] = prefix, mark
                if old:
                    old[1].release()
        return remember

    def rewind(self, rows, through):
        with self.lock:
            self.sync(rows)
            self.through = max(self.through, through)
            index = max(self.marks, default=0)
            mark = self.marks[index][1] if self.marks else None
            return mark, playback_state(rows, self.through, index)
