# -*- coding: utf-8 -*-
# Copyright (c) Alibaba, Inc. and its affiliates.
# Modifications Copyright (c) 2025-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import numpy as np
import torch
from einops import rearrange
from PIL import Image


def convert_to_numpy(image):
    if isinstance(image, Image.Image):
        image = np.array(image)
    elif isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    elif isinstance(image, np.ndarray):
        image = image.copy()
    else:
        raise f'Unsurpport datatype{type(image)}, only surpport np.ndarray, torch.Tensor, Pillow Image.'
    return image

class DepthV2Annotator:
    def __init__(self, cfg, device=None, dtype=None):
        """dtype: the model's dtype (gpu_dtype(device): FP16 on a GPU), FP32 when None."""
        from .dpt import DepthAnythingV2
        
        # Model configurations for different variants
        self.model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        
        # Get model variant from config, default to 'vitl' if not specified
        model_variant = cfg.get('MODEL_VARIANT', 'vitl')
        if model_variant not in self.model_configs:
            raise ValueError(f"Invalid model variant '{model_variant}'. Must be one of: {list(self.model_configs.keys())}")
        
        pretrained_model = cfg['PRETRAINED_MODEL']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
        
        # Get configuration for the selected model variant
        config = self.model_configs[model_variant]
        
        # Initialize model with the appropriate configuration
        self.model = DepthAnythingV2(
            encoder=config['encoder'], 
            features=config['features'], 
            out_channels=config['out_channels']
        ).to(self.device)
        
        self.model.load_state_dict(
            torch.load(
                pretrained_model,
                map_location=self.device,
                weights_only=True
            )
        )
        self.model.eval()
        if dtype is not None:
            self.model.to(dtype)

    @torch.inference_mode()
    @torch.autocast('cuda', enabled=False)
    def forward(self, image):
        image = convert_to_numpy(image)
        depth = self.model.infer_image(image)

        depth_pt = depth.copy()
        depth_pt -= np.min(depth_pt)
        depth_pt /= np.max(depth_pt)
        depth_image = (depth_pt * 255.0).clip(0, 255).astype(np.uint8)

        depth_image = depth_image[..., np.newaxis]
        depth_image = np.repeat(depth_image, 3, axis=2)
        return depth_image


class DepthV2VideoAnnotator(DepthV2Annotator):
    @torch.inference_mode()
    @torch.autocast('cuda', enabled=False)
    def forward(self, frames):
        """DepthV2Annotator.forward of each frame, the frames by batches in the model's dtype (infer_frames)."""
        import cv2
        frames = [convert_to_numpy(np.array(frame)) for frame in frames]
        height, width = frames[0].shape[:2]
        # (infer_image's input: the frame read as BGR, as the released annotator does)
        depths = infer_frames(self.model, frames, lambda frame: depth_input(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255.0, 518), height, width)
        ret_frames = []
        for depth in depths:
            depth -= np.min(depth)
            depth /= np.max(depth)
            ret_frames.append(np.repeat((depth * 255.0).clip(0, 255).astype(np.uint8)[..., np.newaxis], 3, axis=2))
        return ret_frames


# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Depth Anything V2 by batches of frames in FP16 on a GPU. Against FP32 on real frames (an avatar, a furnished room), the ViT-L's normalized
# depth differs by 0.0003 on average and 0.007 at most (an 8-bit step is 0.0039), 2.8x faster with half the VRAM; BF16 differs 7x more.
# Batches hold at most BATCH_BYTES of activations: FRAME_BYTES per input pixel and frame by the model's element size (the ViT-L: 730-750
# measured in FP16, 1.9 KB in FP32: 4 GB for 12 frames at 560x322). By batches, FP32 maps are bit-identical to one frame at a time.
BATCH_BYTES = 512 << 20
FRAME_BYTES = {2: 800, 4: 2000}
MAX_BATCH = 16


def gpu_dtype(device):
    """The dtype Depth Anything V2 runs in on device: FP16 on a GPU, FP32 on the CPU."""
    return torch.float16 if torch.device(device).type == "cuda" else torch.float32


def depth_input(image, size):
    """Depth Anything V2's input for an RGB image of floats in [0, 1] (DepthAnythingV2.image2tensor's preprocessing, the same values), left in
    RAM."""
    import cv2
    from torchvision.transforms import Compose
    from .util.transform import NormalizeImage, PrepareForNet, Resize

    transform = Compose([Resize(width=size, height=size, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC),
                         NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), PrepareForNet()])
    return torch.from_numpy(transform({"image": image})["image"])


def batch_frames(pixels, dtype, budget=BATCH_BYTES):
    """The frames of a batched pass in dtype whose input has this many pixels."""
    return max(1, min(MAX_BATCH, budget // (pixels * FRAME_BYTES[torch.tensor([], dtype=dtype).element_size()])))


def infer_frames(model, frames, prepare, height, width, budget=BATCH_BYTES, map_function=map):
    """The depth maps (height, width) float32 of frames, prepare(frame) giving each one's input (depth_input), by batches of at most budget
    bytes of activations in the model's dtype; map_function prepares a batch's inputs (a thread pool's map)."""
    parameter = next(model.parameters())
    first = prepare(frames[0])
    batch, depths = batch_frames(first.shape[-2] * first.shape[-1], parameter.dtype, budget), []
    with torch.inference_mode():
        for start in range(0, len(frames), batch):
            images = [first, *map_function(prepare, frames[1:batch])] if start == 0 else list(map_function(prepare, frames[start:start + batch]))
            depth = model.forward(torch.stack(images).to(parameter.device, parameter.dtype)).float()
            depths += list(torch.nn.functional.interpolate(depth[:, None], (height, width), mode="bilinear", align_corners=True)[:, 0].cpu().numpy())
    return depths
