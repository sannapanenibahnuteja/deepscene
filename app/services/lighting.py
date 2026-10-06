"""Image-based illumination approximation from LAB and luminance gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class LightingResult:
    field: np.ndarray
    heatmap: Image.Image
    direction: tuple[float, float]
    ambient: float
    confidence: float
    metadata: dict[str, Any]


class LightingService:
    def analyze(self, image: Image.Image) -> LightingResult:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        luminance = lab[:, :, 0] / 100
        sigma = max(2.0, min(image.size) / 24)
        smooth = cv2.GaussianBlur(luminance, (0, 0), sigma)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.hypot(gx, gy)
        vector = np.array([gx.mean(), gy.mean()], dtype=np.float64)
        vector_norm = float(np.linalg.norm(vector))
        confidence = float(np.clip(vector_norm / (float(magnitude.mean()) + 1e-7), 0, 1))
        # Uniform illumination has no measurable direction. Zero confidence
        # suppresses directional shadows, leaving only contact occlusion.
        direction = tuple(float(value) for value in vector / vector_norm) if vector_norm > 1e-6 else (0.0, 0.0)
        ambient = float(np.clip(np.percentile(smooth, 25), 0, 1))
        field = np.clip(cv2.GaussianBlur(rgb, (0, 0), sigma), 0, 1).astype(np.float32)
        heat = cv2.applyColorMap(np.round(smooth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        return LightingResult(
            field=field,
            heatmap=Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
            direction=direction,
            ambient=ambient,
            confidence=confidence,
            metadata={
                "direction_xy": list(direction),
                "direction_convention": "toward brighter image region; x right, y down",
                "ambient_intensity": ambient,
                "direction_confidence": confidence,
                "method": "LAB luminance, low-frequency Sobel gradients, RGB illumination field",
                "limitation": "single-image appearance heuristic, not calibrated 3D light recovery",
            },
        )
