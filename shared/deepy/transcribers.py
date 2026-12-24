# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP's transcribers (Whisper medium and large-v3, NVIDIA's for live voice), each kept ready for every feature that reads speech.

A model is built at its first use on the GPU, on an MMGP offload object of its own, its weights in RAM the pages of their file. After each use it
leaves VRAM and keeps its CUDA graphs: the next one loads it again in a fraction of a second (without the MMGP allocator, its graphs are made
again too). Memory profile 0 with a zero budget requests the whole model in VRAM on each load."""
import collections
import contextlib
import threading

import torch
from mmgp import allocator, cuda_graphs, memory_pressure, offload, runtime

from shared.deepy.assets import NEMOTRON_ASR, TRANSCRIBER_REGISTRY_NAMES
from shared.deepy.transcription import cpu_ready, load_transcriber
from shared.utils import offload_registry
from shared.utils.default_device import keep_default_device

_transcribers = {}  # name -> SharedTranscriber
_building = threading.Lock()
_staying = collections.Counter()  # name -> how many of its users keep it in VRAM


class _IdleGraphs:
    """Offer the live reader's graph pools before MMGP evicts preloaded blocks."""

    def __init__(self, reader):
        self.reader = reader
        memory_pressure.register(self, priority=0.5)  # after expert copies (0), before preloaded blocks (1)

    def on_pressure(self, need):
        return self.reader.on_pressure(need, graphs_only=True)


class SharedTranscriber:
    PRESSURE_PRIORITY = 3  # its VRAM goes after the expert copies and states (0), the preloaded blocks (1) and the disposable caches (2)

    def __init__(self, name, model):
        self.name, self.model = name, model
        self.lock = threading.Lock()  # one use at a time
        self.utterances = 0
        if "alignment_heads" in model._buffers:  # (Whisper's: a sparse tensor, which MMGP cannot move, read in RAM)
            model.__dict__["alignment_heads"] = model._buffers.pop("alignment_heads")
        for module in model.modules():
            module._lock_dtype = torch.float32  # (MMGP converts neither weights nor inputs: each is in the precision it computes in)
        model._model_dtype, model.kept = next(model.parameters()).dtype, allocator.active == "vmm"
        with keep_default_device():
            self.offloadobj = offload.profile({name: model}, profile_no=0, budgets=0, quantizeTransformer=False, convertWeightsFloatTo=None, residencyClass=0, cudaGraphs=[name])
        self.offloadobj.make_suspendable()  # (before its first use: its graphs then own what they read)
        self.idle_graphs = _IdleGraphs(self) if name == NEMOTRON_ASR and model.kept else None
        memory_pressure.register(self, self.PRESSURE_PRIORITY)
        offload_registry.register_offloadobj(TRANSCRIBER_REGISTRY_NAMES[name], self.offloadobj, self.release)

    @torch.inference_mode(False)  # (whatever the mode of its user)
    @torch.no_grad()
    def load(self):
        runtime.ensure_loaded(self.model)

    def rest(self, short=False):
        """The end of a use: its VRAM given back, unless a user keeps it there and the use did not run `short` of VRAM. The layer whose
        transfer had no room then goes with the others: left as it is, the next use would wait for it."""
        if self.model is not None and (short or not (_staying[self.name] and allocator.active == "vmm")):
            self.offloadobj.suspend(collect=False)

    @contextlib.contextmanager
    def utterance(self):
        """Keep the live reader's graphs available between partial readings, including pauses before the message ends."""
        with self.lock:
            self.utterances += 1
        try:
            yield
        finally:
            with self.lock:
                self.utterances -= 1

    def on_pressure(self, need, *, graphs_only=False):
        """Between messages offer the graph pools first. The weights keep their usual, later priority."""
        if need <= 0 or allocator.active != "vmm" or torch.cuda.is_current_stream_capturing() or not self.lock.acquire(blocking=False):
            return 0
        try:
            if self.model is None or self.utterances:
                return 0
            if graphs_only:
                with memory_pressure.giving():
                    return cuda_graphs.suspend(self.model)
            if not self.offloadobj.park():
                return 0
            with memory_pressure.giving():
                return self.offloadobj.reclaim_parked(need)
        finally:
            self.lock.release()

    def release(self):
        """Its end ("Unload Models"), once it has finished reading. The next use builds it again."""
        with self.lock:
            if self.model is None:
                return
            _transcribers.pop(self.name)
            if self.idle_graphs is not None:
                memory_pressure.unregister(self.idle_graphs)
                self.idle_graphs = None
            memory_pressure.unregister(self)
            offload_registry.unregister_offloadobj(TRANSCRIBER_REGISTRY_NAMES[self.name], self.offloadobj)
            cuda_graphs.forget_state(self.model.decoder)
            self.offloadobj.release()
            self.model = self.offloadobj = None


def shared_transcriber(name, check_cancelled=lambda: None, gen=None):
    """The transcriber `name` of the GPU, built when it is not yet (its files downloaded if missing), without a byte of VRAM."""
    with _building:
        if name not in _transcribers:
            with torch.inference_mode(False), torch.no_grad():
                _transcribers[name] = SharedTranscriber(name, load_transcriber(name, torch.device("cpu"), check_cancelled, gen))
        return _transcribers[name]


@contextlib.contextmanager
def transcriber(name, device=None, check_cancelled=lambda: None, gen=None):
    """The model `name` for one use: the shared one, in VRAM and for its caller alone meanwhile, or without CUDA one in FP32 made for this use."""
    if torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")).type != "cuda":
        yield cpu_ready(load_transcriber(name, torch.device("cpu"), check_cancelled, gen))
        return
    while True:
        shared = shared_transcriber(name, check_cancelled, gen)
        with shared.lock:
            if shared.model is None:  # (released meanwhile)
                continue
            short = False
            try:
                shared.load()
                yield shared.model
            except torch.OutOfMemoryError:
                short = True
                raise
            finally:
                shared.rest(short)
            return


def stay(name):
    """`name` stays in VRAM from its next use on, until rest(name): a model short of VRAM can still take its place, which only the MMGP
    allocator allows (without it, nothing stays)."""
    _staying[name] += 1


def rest(name):
    _staying[name] -= 1
    shared = _transcribers.get(name)
    if shared is not None:
        with shared.lock:
            shared.rest()


@contextlib.contextmanager
def staying(name):
    stay(name)
    try:
        yield
    finally:
        rest(name)
