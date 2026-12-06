"""SAM2 scene masks from a grid of prompts and box-guided object masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

from app.services.runtime import InferenceRuntime, move_inputs


@dataclass
class Segment:
    mask: np.ndarray
    score: float

    def metadata(self) -> dict[str, Any]:
        ys, xs = np.nonzero(self.mask)
        return {
            "score": round(self.score, 5),
            "area": int(self.mask.sum()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if len(xs)
            else [0, 0, 0, 0],
        }


@dataclass
class SegmentationResult:
    mask: np.ndarray
    segments: list[Segment]
    metadata: dict[str, Any]


def select_segments(candidates: list[Segment], shape: tuple[int, int]) -> SegmentationResult:
    """Suppress duplicate masks while retaining overlapping distinct objects."""
    area = shape[0] * shape[1]
    kept: list[Segment] = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        pixels = int(candidate.mask.sum())
        if candidate.score < 0.65 or pixels < max(8, area * 0.0005) or pixels > area * 0.95:
            continue
        if any(
            np.logical_and(candidate.mask, item.mask).sum()
            / max(1, np.logical_or(candidate.mask, item.mask).sum())
            > 0.85
            for item in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) == 64:
            break
    mask = np.zeros(shape, dtype=np.float32)
    for segment in kept:
        mask[segment.mask] = np.maximum(mask[segment.mask], np.clip(segment.score, 0, 1))
    return SegmentationResult(
        mask=mask,
        segments=kept,
        metadata={"count": len(kept), "segments": [item.metadata() for item in kept]},
    )


class SegmentationService:
    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        options = self.runtime.pretrained_options()
        model_id = self.runtime.model_path(self.runtime.settings.sam2_model_id)
        self.processor = Sam2Processor.from_pretrained(model_id, **options)
        self.model = Sam2Model.from_pretrained(
            model_id, torch_dtype=self.runtime.dtype, use_safetensors=True, **options
        ).to(self.runtime.device).eval()

    def analyze(
        self,
        image: Image.Image,
        checkpoint: Callable[[], None] | None = None,
        box: tuple[int, int, int, int] | None = None,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
    ) -> SegmentationResult:
        import torch

        self.load()
        image = image.convert("RGB")
        candidates: list[Segment] = []
        if box is not None:
            prompts = {"input_boxes": [[list(box)]]}
            if points:
                prompts.update(input_points=[[points]], input_labels=[[labels or [1] * len(points)]])
        else:
            # 36 independent point prompts cover the scene; this is unsupervised
            # segmentation and deliberately makes no semantic class claims.
            points = [
                [[float(x), float(y)]]
                for y in np.linspace(image.height / 12, image.height * 11 / 12, 6)
                for x in np.linspace(image.width / 12, image.width * 11 / 12, 6)
            ]
            prompts = {"input_points": [points], "input_labels": [[[1] for _ in points]]}
        inputs = self.processor(images=image, return_tensors="pt", **prompts)
        original_sizes = inputs["original_sizes"]
        inputs = move_inputs(inputs, self.runtime.device, self.runtime.dtype)
        batch_count = 1 if box is not None else 36
        embeddings = None
        with torch.inference_mode():
            for start in range(0, batch_count, 6):
                if checkpoint is not None:
                    checkpoint()
                model_inputs = {
                    key: value[:, start : start + 6]
                    for key, value in inputs.items()
                    if key in {"input_points", "input_labels", "input_boxes"}
                }
                if embeddings is None:
                    model_inputs["pixel_values"] = inputs["pixel_values"]
                else:
                    model_inputs["image_embeddings"] = embeddings
                outputs = self.model(**model_inputs, multimask_output=True)
                embeddings = outputs.image_embeddings
                if box is not None:
                    # A box can produce both foreground and surrounding-background
                    # hypotheses. Keep all candidates for insertion-aware selection.
                    masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), original_sizes)[0]
                    for index, score in enumerate(outputs.iou_scores[0, 0].float().cpu().tolist()):
                        candidates.append(Segment(masks[0, index].numpy().astype(bool), float(score)))
                    del outputs, masks
                    continue
                scores, indices = outputs.iou_scores[0].max(dim=-1)
                # Upsample only the best mask per prompt, avoiding 3x RAM use.
                best = torch.stack(
                    [outputs.pred_masks[0, index, choice] for index, choice in enumerate(indices)]
                )[None, :, None]
                masks = self.processor.post_process_masks(best.cpu(), original_sizes)[0]
                for index, score in enumerate(scores.float().cpu().tolist()):
                    candidates.append(Segment(masks[index, 0].numpy().astype(bool), float(score)))
                del outputs, best, masks
        result = select_segments(candidates, (image.height, image.width))
        result.metadata["model"] = self.runtime.settings.sam2_model_id
        result.metadata["sampling"] = "box" if box is not None else "6x6 grid"
        return result

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self.runtime.clear_memory()
