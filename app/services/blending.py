"""Region-only color adaptation, Poisson blending, and inward edge feathering."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def color_match(source: np.ndarray, target: np.ndarray, mask: np.ndarray, method: str = "lab") -> np.ndarray:
    if method not in {"lab", "histogram", "none"}:
        raise ValueError("color_method must be lab, histogram, or none")
    source = np.asarray(source, dtype=np.uint8)
    target = np.asarray(target, dtype=np.uint8)
    active = np.asarray(mask, dtype=bool)
    if source.shape != target.shape or source.shape[:2] != active.shape:
        raise ValueError("Color matching inputs must have matching dimensions")
    result = source.copy()
    if method == "none" or active.sum() < 16:
        return result
    radius = max(3, int(min(active.shape) * 0.025))
    ring = cv2.dilate(active.astype(np.uint8), np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)).astype(bool) & ~active
    if ring.sum() < 16:
        return result
    if method == "histogram":
        from skimage.exposure import match_histograms

        adjusted = match_histograms(source[active], target[ring], channel_axis=-1)
        result[active] = np.clip(0.75 * source[active] + 0.25 * adjusted, 0, 255).astype(np.uint8)
        return result
    source_lab = cv2.cvtColor(source.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    target_lab = cv2.cvtColor(target.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    source_pixels, target_pixels = source_lab[active], target_lab[ring]
    scale = np.clip(target_pixels.std(axis=0) / np.maximum(source_pixels.std(axis=0), 1), 0.7, 1.3)
    transfer = (source_pixels - source_pixels.mean(axis=0)) * scale + target_pixels.mean(axis=0)
    # Preserve material color by applying a restrained local correction.
    source_lab[active] = 0.75 * source_pixels + 0.25 * transfer
    adjusted_rgb = cv2.cvtColor(source_lab, cv2.COLOR_LAB2RGB)
    result[active] = np.clip(np.round(adjusted_rgb[active] * 255), 0, 255).astype(np.uint8)
    return result


def inward_feather(mask: np.ndarray, radius: float = 3.0) -> np.ndarray:
    binary = np.asarray(mask, dtype=np.uint8)
    if radius <= 0:
        return binary.astype(np.float32)
    padded = np.pad(binary, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    alpha = np.clip(distance / radius, 0, 1)
    return (alpha * alpha * (3 - 2 * alpha)).astype(np.float32)


def blend_region(
    background: Image.Image,
    generated: Image.Image,
    mask: np.ndarray,
    color_method: str = "lab",
    feather_radius: float = 3.0,
) -> Image.Image:
    """Write only masked pixels; OpenCV's solver cannot alter the rest of a scene."""
    target = np.asarray(background.convert("RGB"))
    source = np.asarray(generated.convert("RGB"))
    active = np.asarray(mask, dtype=bool)
    source = color_match(source, target, active, color_method)
    if not active.any():
        return background.convert("RGB").copy()
    ys, xs = np.nonzero(active)
    clone = source
    if len(xs) >= 16 and xs.max() > xs.min() + 2 and ys.max() > ys.min() + 2:
        # Padding lets seam masks touch the image boundary safely. Explicitly
        # reapplying the active mask below provides pixel-exact preservation.
        padding = 8
        padded_source = cv2.copyMakeBorder(source, padding, padding, padding, padding, cv2.BORDER_REFLECT)
        padded_target = cv2.copyMakeBorder(target, padding, padding, padding, padding, cv2.BORDER_REFLECT)
        padded_mask = np.pad(active.astype(np.uint8) * 255, padding)
        x, y, width, height = cv2.boundingRect(padded_mask)
        try:
            solved = cv2.seamlessClone(
                cv2.cvtColor(padded_source, cv2.COLOR_RGB2BGR),
                cv2.cvtColor(padded_target, cv2.COLOR_RGB2BGR),
                padded_mask,
                (x + width // 2, y + height // 2),
                cv2.NORMAL_CLONE,
            )
            solved = cv2.cvtColor(solved, cv2.COLOR_BGR2RGB)[padding:-padding, padding:-padding]
            # Retain generated albedo while borrowing Poisson boundary behavior.
            clone = np.round(0.65 * source.astype(np.float32) + 0.35 * solved.astype(np.float32)).astype(np.uint8)
        except cv2.error:
            logger.warning("Poisson solver rejected a degenerate mask; using region feathering", exc_info=True)
    alpha = inward_feather(active, feather_radius)[:, :, None]
    composite = np.round(alpha * clone + (1 - alpha) * target).astype(np.uint8)
    composite[~active] = target[~active]
    return Image.fromarray(composite)
