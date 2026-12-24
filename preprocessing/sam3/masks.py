# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Shared SAM3 inference for Magic Mask and Mask Generator."""

import hashlib
import threading
from collections import Counter
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from shared.utils import offload_registry
from shared.utils.cancellation import check_cancelled
from shared.utils.text_encoder_cache import TextEncoderCache
from . import preprocessor as sam, warmup

FILL_HOLE_AREA = 2
_OWNER = "SAM3"
_lock = threading.RLock()
_loaded = None
_stop_warmup = threading.Event()
_prime_job = None
_preview_gpu_lock = threading.Lock()
_preview_gpu = None


class _MaskCache:
    """CPU data scoped to one loaded predictor, serialized by _lock."""

    def __init__(self, *, preload_text=False):
        self.text = TextEncoderCache(max_size_mb=16)
        self.preload_text = preload_text
        self.preview_key = None
        self.preview_pixels = None
        self.preview_embedding = None

    def prepare(self, frames, model, groups, start_frame):
        from .model.io_utils import VideoFrames

        if not VideoFrames.supports(model.image_mean, model.image_std):
            return [Image.fromarray(f) for f in frames], None

        # A video often starts with the frame just previewed in the editor.
        # Only seed that exact single-frame range, never a larger batch.
        single = len(frames) == 1
        anchor = 0 if single or not groups else groups[0][0]["frame_idx"] - start_frame
        match = False
        key = None
        if single or (self.preview_key is not None and 0 <= anchor < len(frames)):
            frame = np.ascontiguousarray(frames[anchor])
            key = (frame.shape, frame.dtype, model.image_size, hashlib.sha256(frame).digest())
            match = key == self.preview_key
        if single and match:
            batch = VideoFrames(self.preview_pixels, original_size=frames[0].shape[:2])
        else:
            batch = VideoFrames.from_images(frames, model.image_size, check=check_cancelled)
        if match:
            batch.embeddings[anchor, anchor + 1] = self.preview_embedding
        if single:
            batch.cache_types = ("points", "keyword")
            batch.cache_room = 32 << 20
            return batch, key

        # Only store ranges likely to be requested again. Grounding normally
        # processes several frames at once, point tracking always processes one.
        counts = Counter(group[0]["type"] for group in groups)
        batch.cache_types = {kind for kind, count in counts.items() if count > 1}
        if len(groups) > 1 and model.batched_grounding_batch_size == 1:
            batch.cache_types = set(counts)
        if batch.cache_types:
            import psutil
            batch.cache_room = min(512 << 20, psutil.virtual_memory().available // 16)
        return batch, None

    def remember(self, batch, key):
        # Never retain the session, its VRAM window, or the feature pyramids.
        if key is not None and (0, 1) in batch.embeddings:
            self.preview_key = key
            self.preview_pixels = batch.tensors
            self.preview_embedding = batch.embeddings[0, 1]


def interrupt_warmup():
    """Yield to a real GPU request at the next boundary between captures."""
    _stop_warmup.set()


def suspend():
    """Free weight and graph VRAM while retaining the CPU model and replay addresses."""
    interrupt_warmup()
    with _lock:
        if _loaded is not None and _loaded[2] is not None:
            _loaded[2].suspend(collect=False)


def release():
    global _loaded
    interrupt_warmup()
    with _lock:
        if _loaded is None:
            return
        predictor, _, manager, _ = _loaded
        _loaded = None
        if manager is not None:
            offload_registry.unregister_offloadobj(_OWNER, manager)
            manager.release()
        predictor.shutdown()


def _initialize_vmm():
    # MMGP's VMM reports zero room until the first allocation. Plugins can
    # start SAM3 directly, without opening the Magic Mask preview first.
    if not torch.cuda.memory_reserved():
        torch.empty(1, device="cuda", dtype=torch.uint8)


def load(*, state=None):
    """Preload SAM3 and prepare the two interactive paths on an idle worker.

    A foreground session loads directly instead. Never start a competing
    GPU worker inside a video job or a generation that already owns the GPU.
    """
    with _lock:
        if _loaded is not None:
            return _loaded
        _stop_warmup.clear()
        loaded = _load()
        if loaded[3].preload_text:
            threading.Thread(target=_warm_loaded, args=(loaded[3], state),
                             name="SAM3 preview warmup", daemon=True).start()
        return loaded


def _load(*, prepare_stream=False):
    from mmgp import allocator, cuda_graphs, offload, runtime

    global _loaded
    with _lock:
        if _loaded is not None:
            return _loaded
        predictor = None
        try:
            # Only the idle popup worker already owns the GPU here. Finish
            # all speculative CUDA work before profile() can record a graph.
            prime = prepare_stream and allocator.active == "vmm"
            pending = _prime_job if prime and _prime_job is not None and not _prime_job.done() else None
            with warmup.during_load() if prime and pending is None else nullcontext():
                predictor = sam.load_sam3_mask_predictor(include_text_encoder=False, manual_model_loading=True)
                # Construction enters thread-local autocast contexts. The next edit
                # can run on a different worker, so scope them per call.
                predictor._exit_bf16_contexts()
                path, _ = sam._checkpoint_path()
                encoder = sam._load_model_builder().build_sam3_text_encoder(checkpoint_path=path, bpe_path=sam._bpe_path())
            if pending is not None:
                pending.result()
            manager = None
            cotenants = None
            if torch.cuda.is_available():
                modules = {"sam3": predictor.model, "sam3_text": encoder}
                # MMGP needs VMM to suspend a graph pool. Without it, every
                # unload would discard the graph and force another capture.
                suspendable_graphs = allocator.active == "vmm"
                if suspendable_graphs:
                    _initialize_vmm()
                    # The editor and video jobs alternate shapes across many
                    # suspensions. Keep their bounded variants as one pass,
                    # without changing the exact input key of each recording.
                    cuda_graphs.register_pass("sam3", *predictor.model.modules(), *encoder.modules())
                # Repeated searches otherwise evict and reload the entire
                # predictor for every new word. Allow both during previews
                # when there is headroom and MMGP can reclaim parked weights.
                if suspendable_graphs and runtime.free_vram() >= (4 << 30):
                    cotenants = {"sam3": ["sam3_text"], "sam3_text": ["sam3"]}
                previous_device = torch.get_default_device()
                try:
                    manager = offload.profile(
                        modules, 0, budgets={key: 0 for key in modules}, quantizeTransformer=False,
                        convertWeightsFloatTo=None, coTenantsMap=cotenants,
                        cudaGraphs=["sam3", "sam3_text"] if suspendable_graphs else False,
                    )
                    manager.make_suspendable()
                finally:
                    torch.set_default_device(None if previous_device.type == "cpu" else previous_device)
                offload_registry.register_offloadobj(_OWNER, manager, release)
            _loaded = predictor, encoder, manager, _MaskCache(preload_text=bool(cotenants))
            return _loaded
        except Exception:
            if predictor is not None:
                predictor.shutdown()
            raise


def _prefetch_preview(model, encoder, *, explicit_preload=False):
    """Prepare interactive CUDA kernels while MMGP transfers both co-tenants."""
    from mmgp import cuda_graphs, runtime

    # capture_stream() can calibrate graph loops. Obtain it before
    # starting asynchronous transfers and independent CUDA operations.
    stream = cuda_graphs.capture_stream(torch.cuda.current_device())
    runtime.prefetch(model, encoder)
    try:
        warmup.prepare_transfer(stream, explicit_preload=explicit_preload)
    finally:
        # Join the prefetch before a capture, including on failure before park.
        runtime.ensure_loaded(model)


def relative_point_prompt(frame_idx, points, labels):
    """Normalized (x, y) points with one add (1) or exclude (0) label per click."""
    return dict(type="points", frame_idx=frame_idx, relative_points=list(points), labels=list(labels))


def point_prompt(frame_idx, points, labels, width, height):
    relative = np.asarray(points, dtype=np.float32).copy()
    relative[:, 0] = np.clip(relative[:, 0], 0, width - 1) / max(width - 1, 1)
    relative[:, 1] = np.clip(relative[:, 1], 0, height - 1) / max(height - 1, 1)
    return dict(relative_point_prompt(frame_idx, relative.tolist(), labels), points=list(points))


def keyword_prompt(frame_idx, keyword):
    return dict(type="keyword", frame_idx=frame_idx, keyword=keyword)


@contextmanager
def _session(frames, prompts, check, batch_size=None, groups=(), start_frame=0, point_sessions=None, *, encode_only=False, warm_cache=None):
    from mmgp import runtime

    if not encode_only and warm_cache is None:
        interrupt_warmup()
    with _lock, torch.inference_mode():
        check()
        predictor, encoder, manager, cache = _load(prepare_stream=encode_only)
        if warm_cache is not None:
            cache = warm_cache
        session_id = resource = None
        completed = False
        if manager is not None:
            manager.unpark()
        try:
            predictor.model.batched_grounding_batch_size = sam.resolve_sam3_grounding_batch_size(batch_size)
            device = sam.get_accelerator_device()
            encoded = {}
            try:
                for key in dict.fromkeys(p["keyword"] for p in prompts if p["type"] == "keyword"):
                    check()
                    # The mask API's text requests always use TEXT_ID_FOR_TEXT
                    # (row zero). Clicks use the interactive head directly.
                    outputs = sam._encode_text_outputs(
                        encoder, [key], device, managed=manager is not None, cache=cache.text,
                    )
                    encoded[key] = sam._bf16_prompt_payload(outputs)
                    cache.preload_text = False
            finally:
                if manager is None and device.type == "mps":
                    encoder.to("cpu")
            check()
            if manager is None:
                predictor.load_model_to_gpu()
            else:
                if ((encode_only or warm_cache is not None) and cache.preload_text
                        and not _stop_warmup.is_set() and not runtime.weights_resident(predictor.model)):
                    _prefetch_preview(predictor.model, encoder, explicit_preload=warm_cache is not None)
                else:
                    runtime.ensure_loaded(predictor.model)
                if len(frames) > 1:
                    runtime.unload(encoder)
            with sam._autocast_context():
                if manager is not None:
                    resource, key = cache.prepare(frames, predictor.model, groups, start_frame)
                else:
                    resource, key = [Image.fromarray(f) for f in frames], None
                if encode_only:
                    from .model.io_utils import FrameBatch
                    trunk = predictor.model.detector.backbone.vision_backbone.trunk
                    FrameBatch(resource, 0, 1, device, "points").encode(trunk)
                    yield
                else:
                    session_id = predictor.handle_request(dict(
                        type="start_session", resource_path=resource, offload_video_to_cpu=True,
                        cache_frame_outputs=False, mask_preview=not groups and len(frames) == 1,
                    ))["session_id"]
                    with ExitStack() as peers:
                        if (point_sessions is not None and manager is not None and hasattr(resource, "shared_point_features")
                                and runtime.free_vram() >= (4 << 30)):
                            resource.shared_point_features = {}
                            resource.cache_types = ()
                            point_sessions.append(session_id)
                            for _ in groups[1:]:
                                check()
                                peer = predictor.handle_request(dict(
                                    type="start_session", resource_path=resource,
                                    offload_video_to_cpu=True, cache_frame_outputs=False,
                                ))["session_id"]
                                peers.callback(predictor.close_session, peer, run_gc_collect=False)
                                point_sessions.append(peer)
                        yield predictor, session_id, encoded
                cache.remember(resource, key)
            completed = True
        finally:
            try:
                if session_id is not None:
                    predictor.handle_request(dict(type="close_session", session_id=session_id, run_gc_collect=False))
            finally:
                resource = None
                if manager is not None:
                    predictor._clear_cuda_runtime_caches(predictor.model)
                    # Keep weights reclaimable between edits. Without the MMGP
                    # allocator, return their VRAM immediately.
                    if not completed or not manager.park():
                        manager.suspend(collect=not completed)
                else:
                    predictor.unload_model_from_gpu()


def can_prepare_preview():
    """Only start speculative work with local assets and reclaimable weights."""
    from mmgp import allocator

    loaded = _loaded
    if not torch.cuda.is_available() or allocator.active != "vmm":
        return False
    if loaded is not None:
        return loaded[3].preview_embedding is None
    if sam._checkpoint_path(download=False)[0] is None:
        return False
    try:
        sam._bpe_path()
    except FileNotFoundError:
        return False
    return True


@contextmanager
def _idle_gpu(state):
    from shared.utils.process_locks import release_GPU_ressources, try_acquire_GPU_ressources

    owner = "sam3_prepare"
    if state is not None and not try_acquire_GPU_ressources(state, owner, "SAM3", skip_residents=True):
        yield False
        return
    try:
        yield True
    finally:
        if state is not None:
            release_GPU_ressources(state, owner)


def _prime_installed_preview(state):
    global _preview_gpu
    from shared.utils.process_locks import get_gen_info

    lease = ExitStack()
    try:
        # Never wait for a foreground load. Its graph capture can be waiting on us.
        with _preview_gpu_lock:
            if not _lock.acquire(blocking=False):
                return
            try:
                if _loaded is not None or not can_prepare_preview() or not lease.enter_context(_idle_gpu(state)):
                    return
            finally:
                _lock.release()
            _initialize_vmm()
            if torch.cuda.mem_get_info()[0] < (4 << 30):
                return
            _preview_gpu = get_gen_info(state), lease
        warmup.startup()
    except Exception as exc:
        # The ordinary on-demand path still prepares any missing kernels.
        tqdm.write(f"[SAM3] Preview warmup skipped: {exc}")
    finally:
        with _preview_gpu_lock:
            _preview_gpu = None
            lease.close()


def start_preview_warmup(state):
    """Share one kernel warmup across media fields and apps. A skipped job can retry."""
    global _prime_job
    from concurrent.futures import ThreadPoolExecutor
    from mmgp import allocator, cuda_graphs

    if allocator.active != "vmm" or not torch.cuda.is_available():
        return
    # Never make a media event wait for a GPU reservation or synchronization.
    if not _preview_gpu_lock.acquire(blocking=False):
        return
    try:
        if _loaded is not None or (_prime_job is not None and not _prime_job.done()) or warmup.ready():
            return
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SAM3 preview")
        try:
            _prime_job = pool.submit(_prime_installed_preview, state)
            cuda_graphs.register_capture_dependency(_prime_job)
        finally:
            pool.shutdown(wait=False)
    finally:
        _preview_gpu_lock.release()


@contextmanager
def preview_gpu(state):
    """An early popup can build the CPU model while the media worker finishes CUDA."""
    global _preview_gpu
    from shared.utils.process_locks import get_gen_info

    with ExitStack() as lease:
        with _preview_gpu_lock:
            if _preview_gpu is not None and _preview_gpu[0] is get_gen_info(state):
                # Take over the existing reservation. On cancellation, still
                # join the kernels before returning the GPU to another task.
                lease.enter_context(_preview_gpu[1].pop_all())
                _preview_gpu = None
                lease.callback(_prime_job.result)
                idle = True
            else:
                idle = lease.enter_context(_idle_gpu(state))
        yield idle


def prepare_preview(frame):
    """Run on the popup's background worker while the user can already edit."""
    with _lock:
        if _loaded is not None and _loaded[3].preview_embedding is not None:
            return
        cold = _loaded is None
        if cold:
            _stop_warmup.clear()
        # Leave parked models alone when deciding on speculative work.
        _initialize_vmm()
        if torch.cuda.mem_get_info()[0] < (4 << 30):
            return
        with _session([frame], (), check_cancelled, encode_only=True):
            check_cancelled()
        if cold:
            _warm_prompts(frame, _loaded[3])


def _warm_loaded(cache, state):
    """An explicit preload has no image yet. Use a disposable single-frame cache."""
    with _idle_gpu(state) as idle:
        if not idle:
            return
        with _lock:
            # Never revive an unloaded predictor, including after a rapid reload.
            if _loaded is None or _loaded[3] is not cache or _stop_warmup.is_set():
                return
            if torch.cuda.mem_get_info()[0] >= (4 << 30):
                _warm_prompts(np.zeros((64, 64, 3), dtype=np.uint8), cache)


def _warm_prompts(frame, cache):
    # Borrow the real embedding when available. Synthetic captions, pixels
    # and selections must never enter a user's cache or an editing session.
    if not cache.preload_text or _stop_warmup.is_set():
        return
    scratch = copy(cache)
    scratch.text = TextEncoderCache(max_size_mb=16)
    click = relative_point_prompt(0, [[0.5, 0.5]], [1])
    keyword = keyword_prompt(0, "object")
    try:
        for prompt in (click, keyword):
            check_cancelled()
            if _stop_warmup.is_set() or torch.cuda.mem_get_info()[0] < (2 << 30):
                return
            with _session([frame], [prompt], check_cancelled, warm_cache=scratch) as (predictor, session_id, encoded):
                if not _stop_warmup.is_set():
                    _add_prompt(predictor, session_id, encoded, prompt, 0)
        cache.preload_text = False
    except Exception as exc:
        # A failed speculative edit should not prevent a real prompt.
        check_cancelled()
        tqdm.write(f"[SAM3] Preview warmup failed: {exc}")


def can_prepare_keywords():
    loaded = _loaded
    return loaded is not None and loaded[3].preload_text


def prepare_keywords():
    """Prepare a first search while the user is typing, without encoding a guessed prompt."""
    from mmgp import cuda_graphs, runtime

    with _lock, torch.inference_mode():
        if not can_prepare_keywords():
            return
        predictor, encoder, manager, cache = _loaded
        if not runtime.weights_resident(predictor.model) or runtime.weights_resident(encoder):
            return
        if torch.cuda.mem_get_info()[0] < (2 << 30):
            return
        manager.unpark()
        completed = False
        try:
            runtime.ensure_loaded(encoder)
            with cuda_graphs.scope(gated=False):
                if cuda_graphs.is_enabled(predictor.model):
                    cuda_graphs.capture_stream(torch.cuda.current_device())
            cache.preload_text = False
            completed = True
        finally:
            if not completed or not manager.park():
                manager.suspend(collect=not completed)


def _add_prompt(predictor, session_id, encoded, prompt, frame_idx, obj_id=1):
    request = dict(type="add_prompt", session_id=session_id, frame_index=frame_idx)
    if prompt["type"] == "points":
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        request.update(points=torch.as_tensor(prompt["relative_points"], dtype=dtype),
                       point_labels=torch.as_tensor(prompt["labels"], dtype=torch.int32),
                       obj_id=obj_id, rel_coordinates=True, clear_old_points=True)
    else:
        request.update(text=prompt["keyword"], preencoded_text_outputs=encoded[prompt["keyword"]])
    return predictor.handle_request(request)["outputs"]


def preview_output(frame, outputs):
    """Keep only the CPU instance masks and IDs for one reference frame."""
    outputs = outputs or {}
    masks = outputs.get("out_binary_masks")
    result = {"out_binary_masks": np.empty((0, *frame.shape[:2]), dtype=bool) if masks is None else sam._to_numpy(masks)}
    if "out_obj_ids" in outputs:
        result["out_obj_ids"] = sam._to_numpy(outputs["out_obj_ids"])
    return result


def preview(frame, prompts, progress=None):
    """Keep only CPU instance masks and IDs. Each edit is independent of every other session."""
    results = []

    def check():
        check_cancelled()
        if progress is not None:
            progress(len(results), len(prompts))

    with _session([frame], prompts, check) as (predictor, session_id, encoded):
        for prompt in prompts:
            check()
            if results and prompt["type"] == "points":
                predictor.handle_request(dict(type="reset_session", session_id=session_id))
            outputs = _add_prompt(predictor, session_id, encoded, prompt, 0)
            results.append(preview_output(frame, outputs))
    check()
    return results


def preview_mask(frame, outputs, fill_hole_area=FILL_HOLE_AREA):
    mask = sam._sam3_outputs_to_binary_mask(outputs, *frame.shape[:2])
    return sam.fill_sam3_binary_mask_holes(mask, fill_hole_area)


def preview_masks(frame, prompts):
    return [preview_mask(frame, out).astype(np.uint8) for out in preview(frame, prompts)]


def _omitted_track_ids(outputs, omitted_masks):
    # Preview and tracking can reorder rows. Match each removal to at most
    # one track by reference-frame IoU, even for nested or overlapping masks.
    tracks = [(int(obj_id), mask, np.count_nonzero(mask))
              for obj_id, mask in zip(outputs["out_obj_ids"], outputs["out_binary_masks"])]
    matches = []
    for index, removed in enumerate(omitted_masks):
        area = np.count_nonzero(removed)
        for obj_id, mask, size in tracks:
            if 2 * min(area, size) <= max(area, size):
                continue
            overlap = np.count_nonzero(mask & removed)
            if 2 * overlap > max(area, size):
                matches.append((overlap / (area + size - overlap), index, obj_id))
    matched, omitted = set(), set()
    for _, index, obj_id in sorted(matches, reverse=True):
        if index not in matched and obj_id not in omitted:
            matched.add(index)
            omitted.add(obj_id)
    return omitted


class Composition:
    """Apply selections in edit order. Exclusions never consume a palette slot."""

    def __init__(self, shape, palette=None, limit=None, fill_hole_area=FILL_HOLE_AREA):
        self.palette = np.asarray(palette, dtype=np.uint8) if palette is not None else None
        if self.palette is not None:
            limit = len(palette) if limit is None else min(limit, len(palette))
        self.limit = limit
        self.fill_hole_area = fill_hole_area
        self.colors = {}
        self.mask = np.zeros((*shape, 3), dtype=np.uint8) if palette is not None else np.zeros(shape, dtype=bool)

    def merge(self, index, frame_idx, outputs, exclude=False, omitted=None, *, preserve=False):
        frame = self.mask[frame_idx]
        if omitted:
            ids = outputs["out_obj_ids"]
            keep = [i for i, obj_id in enumerate(ids) if int(obj_id) not in omitted]
            if len(keep) < len(ids):
                outputs = dict(out_obj_ids=ids[keep], out_binary_masks=outputs["out_binary_masks"][keep])
        mask = sam._sam3_outputs_to_binary_mask(outputs, *frame.shape[:2], color_palette=None if exclude else self.palette,
                                                 object_color_map=self.colors, max_colored_objects=None if exclude else self.limit,
                                                 fill_hole_area=0 if preserve else self.fill_hole_area, keyword_index=index)
        if mask.ndim == 2:
            mask = sam.fill_sam3_binary_mask_holes(mask, self.fill_hole_area)
            frame[mask] = not exclude
            return mask
        selected = mask.any(axis=-1)
        frame[selected] = mask[selected]
        return selected


def _track_points_together(predictor, sessions, prompts, anchor, direction, composition, check, on_reference):
    # SAM3's multi-object mode applies competition between masks. Separate
    # states preserve overlapping objects and the editor's add/exclude order.
    with ExitStack() as stack:
        streams, references = [], []
        for index, (session, prompt) in enumerate(zip(sessions, prompts)):
            check()
            outputs = _add_prompt(predictor, session, {}, prompt, anchor)
            if on_reference is not None:
                on_reference(prompt, outputs)
            if direction == "backward":
                composition.merge(index, anchor, outputs, prompt.get("exclude", False))
            else:
                references.append(outputs)
            request = dict(type="propagate_in_video", session_id=session, propagation_direction=direction,
                           start_frame_index=anchor, progress_callback=lambda *_: check_cancelled())
            streams.append(stack.enter_context(closing(predictor.handle_stream_request(request))))
        if direction == "backward":
            check(1)
        for results in zip(*streams, strict=True):
            frame = results[0]["frame_index"]
            for index, result in enumerate(results):
                if result["frame_index"] != frame:
                    raise RuntimeError("SAM3 point tracks returned different frame indices")
                exclude = prompts[index].get("exclude", False)
                if frame == anchor and references:
                    # Preserve the sequential edit order even when the anchor
                    # prediction and the first tracked mask differ slightly.
                    composition.merge(index, frame, references[index], exclude)
                composition.merge(index, frame, result["outputs"], exclude)
            check(1)


def track(frames, prompts, *, start_frame=0, both_directions=True, palette=None, limit=None, progress=None,
          fill_hole_area=FILL_HOLE_AREA, group_points=False, batch_size=None, on_reference=None):
    """Propagate independent selections, sharing decoded frames and preencoded text."""
    count = len(frames)
    composition = Composition((count, *frames[0].shape[:2]), palette, limit, fill_hole_area)
    groups = [[p] for p in prompts if not group_points or p["type"] == "keyword"]
    if group_points:
        points = [p for p in prompts if p["type"] == "points"]
        if points:
            groups.insert(0, points)
    done = 0

    def check(*args):
        nonlocal done
        check_cancelled()
        if args:
            done += 1
        if progress is not None:
            progress(done, total)

    # Limit simultaneous tracker states. Color/limit assignment depends on
    # discovery order across the full clip and keeps its sequential pass.
    shared = (count > 1 and both_directions and not group_points and 1 < len(prompts) <= 4 and palette is None and limit is None
              and all(p["type"] == "points" and p["frame_idx"] == prompts[0]["frame_idx"] for p in prompts))
    point_sessions = [] if shared else None
    total = count if shared else count * len(groups)
    with _session(frames, prompts, check, batch_size, groups, start_frame, point_sessions) as (predictor, session_id, encoded):
        if point_sessions:
            anchor = prompts[0]["frame_idx"] - start_frame
            direction = "forward" if not anchor else "backward" if anchor == count - 1 else "both"
            _track_points_together(predictor, point_sessions, prompts, anchor, direction, composition, check, on_reference)
            return composition.mask
        total = count * len(groups)
        for index, group in enumerate(groups):
            check()
            first = group[0]
            if index and first["type"] == "points":
                predictor.handle_request(dict(type="reset_session", session_id=session_id))
            anchor = first["frame_idx"] - start_frame
            for obj_id, prompt in enumerate(group, 1):
                check()
                outputs = _add_prompt(predictor, session_id, encoded, prompt, prompt["frame_idx"] - start_frame, obj_id)
                if on_reference is not None:
                    on_reference(prompt, outputs)
            exclude = first.get("exclude", False)
            omitted = _omitted_track_ids(outputs, first["omitted_masks"]) if "omitted_masks" in first else None
            if count == 1:
                composition.merge(index, 0, outputs, exclude, omitted)
                done += 1
                continue
            if group_points and first["type"] == "points":
                anchor = 0
            direction = "forward"
            if both_directions and anchor:
                direction = "backward" if anchor == count - 1 else "both"
            # Keep the reference detection even if temporal confirmation suppresses it.
            if not group_points or direction == "backward":
                composition.merge(index, anchor, outputs, exclude, omitted)
            if direction == "backward":
                done += 1
            request = dict(type="propagate_in_video", session_id=session_id, propagation_direction=direction,
                           start_frame_index=anchor, progress_callback=check)
            for result in predictor.handle_stream_request(request):
                composition.merge(index, result["frame_index"], result["outputs"], exclude, omitted)
            done = (index + 1) * count
    check()
    return composition.mask
