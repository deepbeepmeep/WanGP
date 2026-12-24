# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""SAM 3D Body in the reconstruction family. Each detected person gets a separate GLB node."""
from contextlib import contextmanager
import json

from accelerate import init_empty_weights
import numpy as np
import torch
from tqdm import tqdm

from mmgp import cuda_graphs, offload, runtime
from models.recon3d.geometry import opencv_to_gltf
from preprocessing.dwpose.assets import DETECTOR_FILE
from preprocessing.dwpose.detection import inference_detector
from preprocessing.dwpose.yolox import YOLOX
from shared.mesh3d import Mesh, face_normals, meshes_to_glb, preview
from shared.utils import files_locator as fl
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status

from .crop import Crop
from .pose import project, refine
from .rig import Rig
from .settings import DEFAULTS, DINO
from .transformer import Transformer


@contextmanager
def _progress(title, count):
    set_phase_status(title)
    with PhaseProgress(count, title, "blocks") as phase, tqdm(total=count, desc=title, unit="block") as bar:
        def advance():
            phase.advance()
            bar.update()
        yield advance


def _load(module, filename):
    offload.load_model_data(module, filename, writable_tensors=False, default_dtype=None)
    module.eval().requires_grad_(False)
    module._convertWeightsFloatTo = None
    for layer in module.modules():
        layer._lock_dtype = None


def _select(boxes, person):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError("No person detected. Try a closer photo or a foreground cutout with a transparent background.")
    boxes = boxes[(boxes[:, 0] + boxes[:, 2]).argsort(kind="stable")]
    if person == -1:
        return boxes
    if person == 0:
        person = int(np.prod(boxes[:, 2:] - boxes[:, :2], axis=-1).argmax()) + 1
    if not 1 <= person <= len(boxes):
        raise ValueError(f"Person {person} is out of range. The photo contains {len(boxes)} detected subject(s).")
    return boxes[person - 1:person]


def _subject(body, box, name):
    return {"node": name, "bbox_xyxy": box.tolist(), "translation_m": body.translation[0].tolist(),
            "keypoints_2d_px": body.pixels[0].tolist(), "keypoints_3d_m": body.points[0].tolist(),
            "joints_3d_m": opencv_to_gltf(body.joints[0]).tolist(), "mhr_model_params": body.params[0].tolist(),
            "mhr_shape": body.shape[0].tolist()}


def _mesh(vertices, faces):
    # MHR is already welded. Each vertex receives 3 to 10 triangle normals, accumulated before rounding for repeatable exports.
    corners = face_normals(vertices, faces).double().repeat_interleave(3, 0)
    sums = torch.zeros_like(vertices, dtype=corners.dtype).index_add_(0, faces.flatten(), corners).float()
    return Mesh(vertices, faces, torch.nn.functional.normalize(sums, dim=-1))


class Pipeline:
    def __init__(self, filename, model_type, architecture, save_quantized=False):
        self._interrupt = False
        self.architecture = architecture
        with init_empty_weights(include_buffers=True):
            self.transformer = Transformer(architecture == DINO).to(dtype=torch.bfloat16)
            rig = Rig()
            self.detector = YOLOX()
        _load(self.transformer, filename)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None,
                                 convrot_prefixes=("backbone.blocks.", "decoder.layers.", "decoder_hand.layers."))
        _load(rig, fl.locate_file("sam_3d_body/mhr_lod1.safetensors"))
        self.transformer.rig = rig
        _load(self.detector, fl.locate_file(f"pose/{DETECTOR_FILE}"))

    def detect(self, images):
        x = torch.as_tensor(images, device=runtime.execution_device(self.detector), dtype=next(self.detector.parameters()).dtype)
        return self.detector(x).float().cpu().numpy()

    def _estimate(self, rgb, crop, full, suffix):
        model = self.transformer
        runtime.next_block(model.backbone.blocks[-1], model.decoder.layers[0])
        runtime.next_block(model.decoder.layers[-1], None)
        with _progress("Estimating Body Pose" + suffix, 38) as advance:
            features = model(crop.inputs(model.backbone.dino, torch.bfloat16), crop.mask, advance)
            body = model.decode(features, crop, False, advance)
        boxes = crop.hand_boxes(body.boxes) if full else None
        if boxes is not None:
            runtime.next_block(model.backbone.blocks[-1], model.decoder_hand.layers[0])
            runtime.next_block(model.decoder_hand.layers[-1], None)
            with _progress("Estimating Hand Poses" + suffix, 38) as advance:
                hc = Crop(rgb, boxes, crop.center.device, hands=True, focal=crop.focal)
                hf = model(hc.inputs(model.backbone.dino, torch.bfloat16), None, advance)
                hands = model.decode(hf, hc, True, advance)

            def update(previous, prompt):
                with _progress("Refining Body Pose" + suffix, 6) as advance:
                    return model.decode(features, crop, False, advance, previous, prompt)

            body = refine(model.rig, body, crop, hands, hc, update)
        check_abort()
        project(model.rig, body, crop, body.camera, final=True)
        return body

    @generation_progress
    @torch.inference_mode()
    def generate(self, model_mode, custom_settings, original_input_ref_images, callback=None, set_progress_status=None, **kwargs):
        if len(original_input_ref_images or []) != 1 or model_mode not in ("full", "body"):
            raise ValueError("Choose one photo and a supported SAM 3D Body pose mode.")
        settings = DEFAULTS | (custom_settings or {})
        set_phase_status("Locating People")
        photo = original_input_ref_images[0]
        rgb = np.asarray(photo.convert("RGB"))
        mask = None
        if "A" in photo.getbands() and photo.getchannel("A").getextrema()[0] < 128:
            alpha = photo.getchannel("A").point(lambda x: int(x >= 128))
            bounds = alpha.getbbox()
            if bounds is None:
                raise ValueError("The photo is fully transparent. Supply a visible foreground subject.")
            boxes, mask = [bounds], np.asarray(alpha)
        else:
            boxes = inference_detector(self, rgb[:, :, ::-1])
        check_abort()
        boxes = _select(boxes, int(settings["person"]))
        device = runtime.execution_device(self.transformer)
        parts, people = [], []
        for i, box in enumerate(boxes):
            check_abort()
            suffix = f" - Person {i + 1}/{len(boxes)}" if len(boxes) > 1 else ""
            crop = Crop(rgb, box[None], device, mask=mask, focal=float(settings["focal_length"]))
            body = self._estimate(rgb, crop, model_mode == "full", suffix)
            vertices = body.vertices[0] + opencv_to_gltf(body.translation)[0]
            faces = self.transformer.rig.faces
            parts.append(_mesh(vertices, faces))
            people.append(_subject(body, box, f"Person {i + 1}"))
            del body
        check_abort()
        set_phase_status("Rendering Preview")
        combined = parts[0] if len(parts) == 1 else Mesh(
            torch.cat([p.vertices for p in parts]), torch.cat([p.faces + i * len(p.vertices) for i, p in enumerate(parts)]),
            torch.cat([p.normals for p in parts]))
        with cuda_graphs.scope():
            image = cuda_graphs.pooled(self.transformer, preview, combined)
        check_abort()
        set_phase_status("Exporting Body Mesh")
        data = {"architecture": self.architecture, "mode": model_mode, "image_size_wh": photo.size, "focal_length_px": crop.focal,
                "principal_point_px": crop.origin.tolist(), "rig": "MHR LOD1",
                "coordinates": "Pixels from top left. 3D landmarks and joints are relative to the body, X right, Y down, Z forward. "
                               "Add translation_m for camera space. Negate camera Y and Z for GLB coordinates in metres.",
                "people": people}
        metadata = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        glb = meshes_to_glb(parts, [p["node"] for p in people])
        return {"x": image[:, None], "meshes": [glb], "side_files": {"_pose.json": metadata}}
