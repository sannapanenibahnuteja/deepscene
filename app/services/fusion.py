"""Five scene channels plus an explicit adapter for pretrained depth ControlNet."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def fuse_cues(segmentation: np.ndarray, depth: np.ndarray, lighting: np.ndarray) -> Any:
    """Return float32 [1, 5, H, W]: segmentation, inverse depth, illumination RGB.

    This is a scene representation, not a claim that a three-channel pretrained
    ControlNet has learned to consume five channels. Use depth_control_image.
    """
    import torch

    segmentation = np.asarray(segmentation, dtype=np.float32)
    depth = np.asarray(depth, dtype=np.float32)
    lighting = np.asarray(lighting, dtype=np.float32)
    if segmentation.ndim != 2 or depth.shape != segmentation.shape:
        raise ValueError("Segmentation and depth must share [H, W] dimensions")
    if lighting.shape != (*segmentation.shape, 3):
        raise ValueError("Lighting must have [H, W, 3] dimensions")
    channels = np.concatenate([segmentation[None], depth[None], lighting.transpose(2, 0, 1)])
    if not np.isfinite(channels).all():
        raise ValueError("Scene cues must contain only finite values")
    return torch.from_numpy(np.ascontiguousarray(np.clip(channels, 0, 1)))[None]


def depth_control_image(scene_tensor: Any) -> Image.Image:
    """Select depth and repeat it in RGB for the checkpoint's three input channels."""
    if tuple(scene_tensor.shape[:2]) != (1, 5) or scene_tensor.ndim != 4:
        raise ValueError("Expected one five-channel scene tensor [1, 5, H, W]")
    depth = scene_tensor[0, 1].detach().float().cpu().numpy()
    if not np.isfinite(depth).all():
        raise ValueError("Control depth must be finite")
    gray = np.round(np.clip(depth, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.repeat(gray[:, :, None], 3, axis=2))
