"""Contact and directional soft shadows from an observed object silhouette."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.services.lighting import LightingResult


@dataclass
class ShadowResult:
    image: Image.Image
    alpha: np.ndarray


def create_shadow(
    image: Image.Image,
    object_mask: np.ndarray,
    lighting: LightingResult,
    opacity: float = 0.3,
    blur: float = 8.0,
    protected_mask: np.ndarray | None = None,
) -> ShadowResult:
    """Approximate projection onto a local horizontal support surface.

    Shadows are excluded from the object and protected foreground; this is a
    bounded image-space approximation, not a measured 3D surface reconstruction.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    shape = rgb.shape[:2]
    if object_mask.shape != shape:
        raise ValueError("Shadow silhouette must match image dimensions")
    if not 0 <= opacity <= 0.8 or not 0 <= blur <= 50:
        raise ValueError("Shadow opacity or blur is outside supported bounds")
    ys, xs = np.nonzero(object_mask)
    alpha = np.zeros(shape, dtype=np.float32)
    if len(xs) < 8 or opacity == 0:
        return ShadowResult(image.convert("RGB").copy(), alpha)
    base_y = float(np.percentile(ys, 98))
    feet = xs[ys >= np.percentile(ys, 92)]
    center_x = int(np.median(feet))
    footprint = max(2, int((np.percentile(feet, 95) - np.percentile(feet, 5)) / 2))
    contact = np.zeros(shape, dtype=np.float32)
    cv2.ellipse(
        contact,
        (center_x, int(base_y)),
        (footprint, max(2, int((ys.max() - ys.min()) * 0.025))),
        0, 0, 360, 1.0, -1,
    )
    contact = cv2.GaussianBlur(contact, (0, 0), max(0.5, blur * 0.3))
    # A monocular image does not locate the table plane in 3D. Projecting the
    # complete upright silhouette produced large vase-shaped stains. Keep the
    # directional part close to the object's feet instead.
    directional = np.zeros(shape, dtype=np.float32)
    offset_x = int(round(-lighting.direction[0] * footprint * 0.3 * lighting.confidence))
    offset_y = max(1, int(round(-lighting.direction[1] * footprint * 0.08 * lighting.confidence)))
    cv2.ellipse(
        directional,
        (int(np.clip(center_x + offset_x, 0, shape[1] - 1)), int(np.clip(base_y + offset_y, 0, shape[0] - 1))),
        (max(2, int(footprint * 1.2)), max(2, int((ys.max() - ys.min()) * 0.04))),
        0, 0, 360, 1.0, -1,
    )
    directional = cv2.GaussianBlur(directional, (0, 0), max(0.5, blur * 0.7))
    alpha = opacity * np.maximum(contact * 0.85, directional * 0.3 * lighting.confidence)
    alpha[object_mask.astype(bool)] = 0
    if protected_mask is not None:
        if protected_mask.shape != shape:
            raise ValueError("Protected shadow mask must match image dimensions")
        alpha[protected_mask.astype(bool)] = 0
    alpha[alpha < 1 / 255] = 0
    alpha = np.clip(alpha, 0, opacity)
    shadowed = np.round(rgb * (1 - alpha[:, :, None])).astype(np.uint8)
    return ShadowResult(Image.fromarray(shadowed), alpha)
