# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Common control-video editing workflow for a clocked camera or a video file.

Models own the input crop, chunk sizes and inference. EditOutput owns delivery
from the decoder to the live view and recording on the source's media clock.
"""
from contextlib import closing, contextmanager
from time import monotonic

TINY_VIDEO_VAE = "taew2_2"
LIGHT_DECODER = "vidu_s3_lightvae_decoder_bf16.safetensors"
DBM_LIGHT_DECODER = "vidu_s3_lightvae_decoder_dbm_bf16.safetensors"
DECODER_RESIDENCY = ("LightVAE and Tiny VAE can share VRAM with the transformer on profiles 1, 3 and 3+, "
                     "or on any profile with active VRAM preload. The full VAE runs separately.")


def video_decoder_configs(*, avatar=False, graph_stages=()):
    help_text = ("LightVAE balances speed and detail. Tiny VAE is fastest and can soften textures. "
                 "The full Wan 2.2 VAE keeps finer details and takes longer. VAE Tiling applies to Tiny and full decoding.")
    label = "DBM LightVAE (Real Time)" if avatar else "LightVAE (Real Time)"
    configs = {"_id": "video_decoder", "_name": "Video Decoder", "_default_label": label, "_infos": help_text}
    if not avatar:
        configs["_infos"] += ("\n\nTry **DBM LightVAE** if you see a fine grid on skin, fabric or backgrounds. "
                              "It runs at a similar speed and can smooth facial texture or change motion slightly.\n\n"
                              + DECODER_RESIDENCY)
        configs["dbm"] = {"name": "DBM LightVAE (Reduced Grid)", "video_decoder": "light", "light_decoder_file": DBM_LIGHT_DECODER}
    configs["tiny"] = {"name": "Tiny VAE (Fastest)", "video_decoder": "tiny",
                       **({"cuda_graphs": [*graph_stages, "vae"]} if graph_stages else {})}
    configs["full"] = {"name": "Wan 2.2 VAE (Higher Quality)", "video_decoder": "full"}
    return configs


def with_tiny_vae_graphs(model_def):
    """Resolve graph stages after both video codec choices have been applied."""
    stages = model_def.get("cuda_graphs")
    tiny = model_def.get("video_encoder") in ("tiny", "tiny_source", "tiny_feedback") or model_def.get("video_decoder") == "tiny"
    if tiny and isinstance(stages, (tuple, list)) and "vae" not in stages:
        return dict(model_def, cuda_graphs=[*stages, "vae"])
    return model_def


def vae_files(model_def):
    files = []
    decoder = model_def.get("video_decoder", "light")
    if decoder == "light":
        files.append({"repoId": "DeepBeepMeep/Vidu-S3", "sourceFolderList": ["vidu_s3"], "fileList": [[model_def.get("light_decoder_file", LIGHT_DECODER)]]})
    if decoder == "tiny" or model_def.get("video_encoder", "wan") != "wan":
        from shared.tinyvae.decoder import REGISTRY
        checkpoint = REGISTRY["decoders"][TINY_VIDEO_VAE]
        files.append({"repoId": checkpoint["repo"], "sourceFolderList": ["preview_decoders"], "fileList": [[checkpoint["filename"]]]})
    return files


def kv_cache_setting(q4=False):
    choices = [("16-bit (Exact)", "bf16"), ("INT8 (About Half the Video Cache)", "int8")]
    if q4:
        choices.append(("Q4 (28% of the Video Cache, May Change Motion and Detail)", "q4"))
    return {"id": "kv_cache", "name": "KV Cache", "label": "KV Cache for Previous Frames",
            "type": "dropdown", "default": "bf16", "choices": choices}


def live_stats_setting():
    return {"id": "live_stats", "name": "Stats Overlay", "label": "Live Stats (FPS, Time per Chunk, Speed and Skipped Frames)",
            "type": "dropdown", "default": "off", "choices": [("Off", "off"), ("On", "on")]}


def editing_options(q4=False):
    return {
        "keep_frames_video_guide_not_supported": True, "skip_video_guide_preprocess": True,
        "streaming_output": True, "camera_guide": True, "supports_early_stop": True,
        "model_upsamplers": {"spatial": "realtime", "temporal": "realtime"},
        "custom_settings": [
            live_stats_setting(),
            kv_cache_setting(q4),
            {"id": "live_preview", "name": "Live Preview", "label": "Live Preview (Recording Keeps Every Generated Frame)",
             "type": "dropdown", "default": "smooth",
             "choices": [("Smooth Playback", "smooth"), ("Latest Frame per Update (Lowest Latency)", "latest")]},
        ],
    }


def edit_co_tenants(pipe, light, profile, vram_preload):
    """Keep the edit stages together. A preloaded transformer can share VRAM with either small decoder."""
    stages = [name for name in pipe if name.startswith("transformer")]
    if light and (profile in (1, 3, 3.5) or vram_preload):
        stages.append("vae")
    return {name: [other for other in stages if other != name] for name in stages} if len(stages) > 1 else {}


def restore_control_fps(settings):
    """Video-driven editors follow the input clock unless the user supplied a fixed rate."""
    if settings.get("force_fps") in (None, "", "auto"):
        settings["force_fps"] = "control"


def prepare_fps(inputs):
    # generate() gets only a number. Preserve the difference between native
    # timestamps and a fixed rate even when the average rates coincide.
    inputs["custom_settings"] = dict(inputs.get("custom_settings") or {}, _source_fps=inputs.get("force_fps", "control") in ("control", "auto"))


def open_source(guide, fps, frame_num, settings=None, *, record_microphone=True):
    from . import live_stream
    if (settings or {}).get("_source_fps"):
        fps = None
    return live_stream.open_source(guide, fps, max_frames=frame_num, record_microphone=record_microphone)


def video_tensor(pixels, device):
    """RGB bytes in THWC order to a VAE's normalized CTHW input."""
    import torch
    from mmgp import transfer
    frames = transfer.move(torch.from_numpy(pixels), device, torch.float32, non_blocking=True)
    return frames.permute(3, 0, 1, 2).div_(127.5).sub_(1)


def chunks_for(count, step=8):
    return 1 + (max(0, count - 5) + step - 1) // step


def chunks(source, width, height, step=8):
    """Read ahead on disk. A clocked source resumes after the whole first
    update. Keep timestamps only for real frames."""
    import numpy as np
    from . import live_stream
    from .phase_progress import check_abort

    w, h = source.source_size
    scale = max(width / w, height / h)
    w, h = round(w * scale), round(h * scale)
    source.set_size(w, h)
    x, y = (w - width) // 2, (h - height) // 2
    crop = np.s_[y:y+height, x:x+width] if isinstance(source, live_stream.ClockedSource) else None
    initial = (5,) if source.live else (1, 4)
    reads = (step,) if source.live else (4,) * (step // 4)
    with closing(live_stream.ReadAhead(source, initial[0], reads[0])) as reader:
        first = True
        while True:
            frames, times = [], []
            captures = [] if source.live else None
            for count in (initial if first else reads):
                check_abort()
                batch = reader.read(crop=crop)
                if batch is None:
                    break
                data, timestamps = batch
                frames.append(data if crop is not None else data[:, y:y+height, x:x+width])
                times.extend(timestamps)
                if source.live:
                    captures.extend(source.last_captures)
                if len(data) < count:
                    break
            if not frames:
                return
            pixels = np.ascontiguousarray(frames[0]) if len(frames) == 1 else np.concatenate(frames)
            if first and len(times) == 1:
                yield pixels, times, captures
                return
            missing = (5 if first else step) - len(times)
            if missing:
                pixels = np.pad(pixels, ((0, missing), (0, 0), (0, 0), (0, 0)), mode="edge")
            yield pixels, times, captures
            if missing:
                return
            first = False


def tiny_chunks(reader):
    """TAE groups start at frame zero. Supply three future file frames without shifting output timestamps."""
    import numpy as np
    first = True
    current = next(reader, None)
    while current is not None:
        pixels, times, captures = current
        following = next(reader, None)
        future = following[0][:3] if following is not None else pixels[-1:].repeat(3, axis=0)
        yield np.concatenate((pixels if first else pixels[3:], future)), times, captures
        first = False
        current = following


@contextmanager
def stream_tiles(net, stream, count, title, action):
    """Keep the chunk counter visible for fast calls. Give slow VAE passes
    tile progress without holding up live playback for a terminal update."""
    from tqdm import tqdm
    from shared.utils.phase_progress import PhaseProgress, check_abort, set_phase_status

    exact = stream.exact
    total = count * (sum(len(tiles) for _, _, _, tiles in exact.work) if exact is not None else getattr(stream, "tiles_per_chunk", 1))
    phase = PhaseProgress(total, title=title)
    show_at = monotonic() + 1 / 3
    with tqdm(total=total, desc=title, unit="tiles", leave=False, delay=1 / 3, mininterval=1 / 3) as bar:
        def completed(*_):
            if bar.n >= total:  # CUDA graph recording repeats the warmup tiles.
                return
            check_abort()
            bar.update()
            if monotonic() >= show_at:
                phase.advance(bar.n - phase.completed)

        with net.register_forward_hook(completed):
            yield
    if phase.started:
        set_phase_status(action)


class EditOutput:
    """One edit. Drain the RAM writer and optional upsampling worker before closing
    the recorder. On cancellation or failure discard any unfinished output.
    """
    def __init__(self, source, width, height, upsampling, settings, callback, total):
        from mmgp import transfer
        from postprocessing.model_upsampling import ModelUpsampling
        from . import live_stream

        self.source, self.callback, self.total = source, callback, total
        self.last_index, self.next_update, self.previewed = None, 0., False
        self.writer = transfer.RamWriter("live stream", depth=4)
        self.stream = self.upsampler = None
        self.event = None
        self.camera_chunks = 0
        stats = settings.get("live_stats") == "on"
        try:
            if upsampling is not None:
                self.upsampler = ModelUpsampling(upsampling, width, height, source.rate, None, camera=source.live)
            rate = source.rate if self.upsampler is None else self.upsampler.fps_out
            duration = None if source.live or not source.frame_count else source.frame_count / source.rate
            multiplier = self.upsampler.multiplier if self.upsampler is not None else 1
            timed = source.live or source.recording_timing(multiplier)
            self.stream = live_stream.LiveStream(rate, audio_source=source.soundtrack, timed=timed,
                                                 stats=stats, duration=duration)
            if source.live:
                self.stream.camera_preview = settings.get("live_preview", "smooth")
            if stats:
                self.stream.stats.count_skips = source.live
            self.publish = self.stream.publish
            if self.upsampler is not None:
                self.upsampler.sink = self.stream.publish
                if source.live:
                    self.upsampler.on_chunk = self.stream.start_chunk
                elif stats:
                    self.upsampler.on_chunk = self.stream.stats.start_chunk
                self.publish = self.upsampler.publish
        except BaseException:
            self.close()
            raise

    def start(self):
        if self.callback is not None:
            self.callback(-1, None, True, override_num_inference_steps=self.total, progress_unit="chunks")

    def mark_edited(self, device):
        """For a live source, take the next camera sample when the edit is
        ready, overlapping its decode but never queuing edits ahead of it."""
        if device.type == "cuda":
            import torch
            self.event = torch.cuda.Event()
            self.event.record()

    def write(self, pixels, times, captures):
        import torch
        if captures is not None:
            if self.stream.stats is not None:
                self.stream.stats.camera_input(captures, 1 / self.source.min_step, self.source.rate)
            if self.upsampler is not None:
                self.camera_chunks += 1
        ram = torch.empty(pixels.shape, dtype=torch.uint8, device="cpu")
        self.writer.write(ram, pixels, lambda: self.publish(ram.numpy(), times, captures))

    def progress(self, index):
        """Progress is in input chunks even when a temporal upsampler inserts frames. Announce
        the gallery stream once its first processed frame has arrived."""
        if self.event is not None:
            self.event.synchronize()
            self.event = None
        if self.upsampler is not None and self.camera_chunks > 1:
            # Overlap the current edit with delivery of its predecessor. If
            # delivery falls behind, wait here, before sampling the camera
            # again, instead of filling the transfer, upsampler and JPEG queues.
            from .phase_progress import check_abort
            while not self.stream.wait_for_chunk(self.camera_chunks - 1):
                check_abort()
                error = self.writer.error or self.upsampler.error
                if error is not None:
                    raise error
        self.last_index = index
        if self.callback is None:
            return
        preview = self.stream.preview() if not self.previewed and self.stream.frames_published else None
        now = monotonic()
        if preview is None and now < self.next_update and index + 1 != self.total:
            return
        self.callback(index, preview, False, override_num_inference_steps=self.total, progress_unit="chunks")
        self.previewed |= preview is not None
        self.next_update = now + 1 / 3

    def finish(self):
        import torch
        from .phase_progress import check_abort
        self.writer.close()
        self.writer = None
        if self.upsampler is not None:
            self.upsampler.close()
            self.upsampler = None
        count = self.stream.frames_published
        if count and not self.previewed and self.last_index is not None:
            self.progress(self.last_index)
        check_abort()
        stream, self.stream = self.stream, None
        path = stream.close(keep=count > 0)
        if path is not None:
            return {"x": torch.zeros((3, count, 1, 1), device="cpu"), "video_file": path}

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close(abandon=True)
        finally:
            try:
                if self.upsampler is not None:
                    self.upsampler.close(abort=True)
            finally:
                if self.stream is not None:
                    self.stream.close(keep=False)
