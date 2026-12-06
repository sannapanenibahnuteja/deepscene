"""Depth Anything V2 relative inverse depth, normalized to [0, 1]."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from app.services.runtime import InferenceRuntime, move_inputs


def normalize_depth(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Depth must be a finite two-dimensional array")
    low, high = np.percentile(values, [1, 99])
    if high - low < 1e-6:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0, 1).astype(np.float32)


@dataclass
class DepthResult:
    values: np.ndarray
    image: Image.Image
    metadata: dict[str, Any]


class DepthService:
    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        options = self.runtime.pretrained_options()
        model_id = self.runtime.model_path(self.runtime.settings.depth_model_id)
        self.processor = AutoImageProcessor.from_pretrained(model_id, **options)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_id, torch_dtype=self.runtime.dtype, use_safetensors=True, **options
        ).to(self.runtime.device).eval()

    def analyze(self, image: Image.Image) -> DepthResult:
        import torch
        import torch.nn.functional as functional

        self.load()
        inputs = move_inputs(
            self.processor(images=image.convert("RGB"), return_tensors="pt"),
            self.runtime.device,
            self.runtime.dtype,
        )
        with torch.inference_mode():
            prediction = self.model(**inputs).predicted_depth
            prediction = functional.interpolate(
                prediction[:, None].float(),
                size=(image.height, image.width),
                mode="bicubic",
                align_corners=False,
            )[0, 0]
        normalized = normalize_depth(prediction.cpu().numpy())
        return DepthResult(
            values=normalized,
            image=Image.fromarray(np.round(normalized * 65535).astype(np.uint16)),
            metadata={
                "model": self.runtime.settings.depth_model_id,
                "convention": "relative inverse depth; larger is nearer, not metric distance",
                "normalization": "clipped 1st to 99th percentile",
                "png_bits": 16,
            },
        )

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.runtime.clear_memory()
