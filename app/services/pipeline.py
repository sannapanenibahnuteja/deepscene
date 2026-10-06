"""Orchestrate real inference, bounded placement, occlusion, and compositing."""

from __future__ import annotations

import secrets
import time
import re
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from app.core.config import Settings, get_settings
from app.services.blending import blend_region, inward_feather
from app.services.depth import DepthService
from app.services.fusion import fuse_cues
from app.services.generation import GenerationService
from app.services.lighting import LightingService
from app.services.runtime import InferenceRuntime
from app.services.segmentation import SegmentationResult, SegmentationService
from app.services.shadow import create_shadow


@dataclass
class PipelineResult:
    image: Image.Image
    segmentation: Image.Image
    depth: Image.Image
    lighting: Image.Image
    metadata: dict[str, Any]


def working_size(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    if min(size) < 1 or max_side < 8:
        raise ValueError("Image and generation dimensions must be positive")
    scale = min(1.0, max_side / max(size))
    return tuple(max(8, int(dimension * scale) // 8 * 8) for dimension in size)


def placement_mask(
    size: tuple[int, int], placement: dict[str, float]
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x, y, width, height = (float(placement[key]) for key in ("x", "y", "width", "height"))
    if not np.isfinite([x, y, width, height]).all():
        raise ValueError("Placement must be finite")
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > 1 + 1e-8 or y + height > 1 + 1e-8:
        raise ValueError("Placement must be contained in normalized image bounds")
    if width * height > 0.85:
        raise ValueError("Placement may cover at most 85 percent of an image")
    image_width, image_height = size
    x0, y0 = int(x * image_width), int(y * image_height)
    x1 = min(image_width, max(x0 + 1, int(np.ceil((x + width) * image_width))))
    y1 = min(image_height, max(y0 + 1, int(np.ceil((y + height) * image_height))))
    mask = np.zeros((image_height, image_width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask, (x0, y0, x1, y1)


def occlusion_mask(
    segmentation: SegmentationResult,
    depth: np.ndarray,
    region: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[np.ndarray, float]:
    """Keep segmented foreground nearer than the insertion's local support depth."""
    x0, y0, x1, y1 = box
    strip = depth[max(y0, y1 - max(2, (y1 - y0) // 10)) : y1, x0:x1]
    support_depth = float(np.percentile(strip, 35))
    protected = np.zeros_like(region)
    for segment in segmentation.segments:
        # A mask fully inside the insertion box can be replaced. A near object
        # extending across its boundary should visibly occlude the new object.
        if segment.mask.sum() > region.size * 0.5 or not np.any(segment.mask & region):
            continue
        if not np.any(segment.mask & ~region):
            continue
        close = segment.mask & (depth > support_depth + 0.12)
        if np.median(depth[segment.mask]) > support_depth + 0.08:
            protected |= close
    protected = cv2.dilate(protected.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
    return protected, support_depth


def observed_object_mask(
    original: Image.Image,
    generated: Image.Image,
    region: np.ndarray,
    segmentation: SegmentationResult,
    prompt: str = "",
) -> tuple[np.ndarray, str]:
    """Return foreground pixels, keeping generated background and shadows out.

    A box prompt to SAM2 may contain both an object and its generated shadow.
    When the user names a chromatic color, use that color to locate the object.
    RGB difference alone favors dark shadows and can erase a red vase.
    """
    source_rgb = np.asarray(original.convert("RGB"), dtype=np.float32)
    generated_rgb = np.asarray(generated.convert("RGB"), dtype=np.float32)
    delta = np.linalg.norm(
        generated_rgb - source_rgb, axis=2
    )
    boundary = region & ~cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    color_ranges = {
        "red": ((0, 10), (170, 179)),
        "orange": ((7, 22),),
        "yellow": ((20, 38),),
        "green": ((36, 85),),
        "blue": ((88, 132),),
        "purple": ((125, 165),),
        "violet": ((125, 165),),
        "pink": ((160, 179), (0, 10)),
    }
    prompt_words = re.findall(r"[a-z]+", prompt.lower())
    requested_color = next((word for word in prompt_words if word in color_ranges), None)
    open_vessel = bool(set(prompt_words) & {"vase", "vases", "bottle", "bottles", "jar", "jars", "mug", "mugs", "cup", "cups", "jug", "jugs"})
    if requested_color is not None:
        hsv = cv2.cvtColor(generated_rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0]
        matching_hue = np.zeros(region.shape, dtype=bool)
        for low, high in color_ranges[requested_color]:
            matching_hue |= (hue >= low) & (hue <= high)
        # Color is only a seed when it differs from the source scene. The
        # saturation requirement rejects gray/brown shadows in this RGB model.
        seed = region & matching_hue & (hsv[:, :, 1] >= 80) & (delta >= 35)
        strong_red = None
        if requested_color == "red" and open_vessel:
            # Strong chroma locates the painted body, but the dark side of a
            # real vase is less saturated, so it must not replace the seed.
            red_margin = generated_rgb[:, :, 0] - np.maximum(
                generated_rgb[:, :, 1], generated_rgb[:, :, 2]
            )
            strong_red = seed & (red_margin >= 30)
        seed = cv2.morphologyEx(
            seed.astype(np.uint8), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
        minimum_area = max(32, int(region.sum() * 0.005))
        components = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= minimum_area]
        if not components:
            return np.zeros_like(region), f"no {requested_color} object was detected"
        largest = max(components, key=lambda index: int(stats[index, cv2.CC_STAT_AREA]))
        core = labels == largest
        if core.sum() > region.sum() * 0.7 or (core & boundary).sum() > boundary.sum() * 0.25:
            return np.zeros_like(region), f"rejected broad {requested_color} background repaint"
        # SAM can recover a low-saturation rim immediately above the colored
        # body. Restrict this recovery to the top strip; otherwise a dark
        # diffusion shadow beside the vase can be mistaken for its dark side.
        expanded = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        candidates = [
            segment.mask & region for segment in segmentation.segments
            if (segment.mask & core).sum() >= core.sum() * 0.8
        ]
        if candidates:
            candidate = min(candidates, key=lambda item: int(item.sum()))
            ys, _ = np.where(core)
            recovery_radius = max(5, min(14, int((ys.max() - ys.min() + 1) * 0.09)))
            nearby = cv2.dilate(
                core.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (recovery_radius * 2 + 1,) * 2),
            ).astype(bool)
            row = np.arange(region.shape[0])[:, None]
            dark_rim = nearby & candidate & (delta >= 70) & (row < ys.min() + 5)
            expanded = (expanded & candidate & (delta >= 20)) | dark_rim
        else:
            expanded &= delta >= 20
        # SAM sometimes segments the red ceramic wall but leaves out a black
        # opening. Find that opening immediately above the colored neck, using
        # the top slice's horizontal extent rather than the entire placement.
        core_ys, core_xs = np.where(core)
        neck_height = max(6, min(16, int((core_ys.max() - core_ys.min() + 1) * 0.1)))
        neck = core & (np.arange(region.shape[0])[:, None] < core_ys.min() + neck_height)
        neck_xs = np.where(neck)[1] if open_vessel else np.array([], dtype=np.int32)
        if neck_xs.size:
            upper = np.zeros(region.shape, dtype=bool)
            y0 = max(0, int(core_ys.min()) - neck_height)
            y1 = min(region.shape[0], int(core_ys.min()) + neck_height)
            mouth_margin = max(8, int((neck_xs.max() - neck_xs.min() + 1) * 0.3))
            x0 = max(0, int(neck_xs.min()) - mouth_margin)
            x1 = min(region.shape[1], int(neck_xs.max()) + mouth_margin + 1)
            upper[y0:y1, x0:x1] = True
            luminance = cv2.cvtColor(generated_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            expanded |= upper & region & (luminance < 85) & (delta >= 60)
        mask = cv2.morphologyEx(expanded.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
        # A dark oval vase opening can contain a few mask holes after color
        # selection. Fill its interior rows, but only immediately above the
        # colored neck, never across the object body or surrounding scene.
        if neck_xs.size:
            top_stop = min(region.shape[0], int(core_ys.min()) + neck_height)
            for y in range(max(0, int(core_ys.min()) - neck_height), top_stop):
                row_xs = np.flatnonzero(mask[y, x0:x1])
                if row_xs.size >= 2:
                    mask[y, x0 + row_xs.min():x0 + row_xs.max() + 1] = True
        if strong_red is not None and np.any(strong_red & core):
            # The rendered cast shadow often touches the vase's foot. Do not
            # keep a long dark tail below the last strongly red material.
            strong_bottom = int(np.where(strong_red & core)[0].max())
            body_height = int(core_ys.max() - core_ys.min() + 1)
            bottom_margin = max(8, int(body_height * 0.07))
            bottom_limit = strong_bottom + bottom_margin
            mask[bottom_limit + 1:] = False
            # A vase foot narrows below its widest point. A sudden outward
            # spike in those final rows is a touching cast-shadow fragment.
            taper_start = max(int(core_ys.min() + body_height * 0.75), strong_bottom)
            left_cap, right_cap = 0, mask.shape[1] - 1
            for y in range(taper_start, min(bottom_limit + 1, mask.shape[0])):
                row_xs = np.flatnonzero(mask[y])
                if not row_xs.size:
                    continue
                left_cap = max(left_cap, int(row_xs.min()))
                right_cap = min(right_cap, int(row_xs.max()))
                if left_cap <= right_cap:
                    mask[y, :left_cap] = False
                    mask[y, right_cap + 1:] = False
        mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8) >= 0.45
        mask &= region
        validation_core = core
        if strong_red is not None and np.any(strong_red & core):
            validation_core = strong_red & core
        if mask.sum() < minimum_area or (mask & validation_core).sum() < validation_core.sum() * 0.8:
            return np.zeros_like(region), f"could not isolate the {requested_color} object"
        return mask, f"{requested_color} foreground isolated; generated shadow discarded"
    # Estimate reconstruction noise from the region edge. A percentile over the
    # whole edit region labels a fixed fraction as "changed" even for wood repainting.
    edge_noise = float(np.median(delta[boundary])) if boundary.any() else 0.0
    threshold = max(10.0, edge_noise * 2.5)
    changed = (delta > threshold) & region
    options = []
    for segment in segmentation.segments:
        candidate = segment.mask & region
        # Reject a table/wall mask extending far beyond the edit rectangle. Clipping
        # such a mask to the rectangle would turn it into a fake object silhouette.
        if candidate.sum() < 0.7 * max(1, segment.mask.sum()):
            continue
        if candidate.sum() > 0.85 * region.sum():
            continue
        # A background mask can occupy less than 85% of the box while wrapping
        # around a correctly generated object. Never select that inverse mask.
        if (candidate & boundary).sum() / max(1, boundary.sum()) > 0.35:
            continue
        if (candidate & changed).sum() > max(8, changed.sum() * 0.05):
            options.append(candidate)
    if options:
        candidate = max(options, key=lambda item: int((item & changed).sum()))
        values = delta[candidate]
        # A diffusion shadow is normally a weak, broad change; object material
        # contains the high-contrast core.  The percentile keeps this adaptive to
        # dark or light scenes, while the floor avoids treating tiny JPEG noise as
        # an object.  If no meaningful core exists, fail safely rather than blend
        # an entire placement rectangle into the output.
        strong_threshold = max(35.0, float(np.percentile(values, 60)))
        strong = candidate & (delta >= strong_threshold)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), 8)
        minimum_area = max(16, int(region.sum() * 0.002))
        components = [
            index
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= minimum_area
        ]
        if not components:
            return np.zeros_like(region), "rejected SAM2 mask without a high-contrast object core"
        seed_label = max(
            components,
            key=lambda index: float(stats[index, cv2.CC_STAT_AREA])
            * float(delta[labels == index].mean()),
        )
        seed = labels == seed_label
        # Hysteresis-style recovery keeps a natural object outline but limits any
        # model-painted shadow/background to a small perimeter around the object.
        recovery_threshold = max(18.0, min(strong_threshold * 0.6, float(np.percentile(values, 35))))
        recovery = candidate & (delta >= recovery_threshold)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.dilate(seed.astype(np.uint8), kernel).astype(bool) & recovery
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        if mask.sum() < minimum_area:
            return np.zeros_like(region), "rejected SAM2 mask after foreground refinement"
        return mask, "SAM2 box prompt refined to high-contrast foreground; generated shadow discarded"
    cleaned = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    if count <= 1:
        return np.zeros_like(region), "no changed foreground detected"
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    candidate = (labels == largest) & region
    boundary_fraction = (candidate & boundary).sum() / max(1, boundary.sum())
    if candidate.sum() > 0.85 * region.sum() or boundary_fraction > 0.35:
        return np.zeros_like(region), "rejected broad background repainting"
    return candidate, "largest interior changed component; semantic identity is unverified"


def restore_resolution(
    original: Image.Image,
    edited: Image.Image,
    edit_mask: np.ndarray,
    shadow_alpha: np.ndarray,
    protected: np.ndarray,
) -> Image.Image:
    """Restore full resolution, with exact preservation outside finite support."""
    size = original.size
    target = np.asarray(original.convert("RGB"), dtype=np.float32)
    source = np.asarray(edited.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    edit_support = cv2.resize(edit_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    foreground = cv2.resize(protected.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    alpha = cv2.resize(inward_feather(edit_mask, 2), size, interpolation=cv2.INTER_LINEAR)
    alpha[~edit_support | foreground] = 0
    shadow = cv2.resize(shadow_alpha, size, interpolation=cv2.INTER_LINEAR)
    shadow[foreground] = 0
    shadow[shadow < 1 / 255] = 0
    background = target * (1 - shadow[:, :, None])
    result = np.round(source * alpha[:, :, None] + background * (1 - alpha[:, :, None])).astype(np.uint8)
    untouched = (alpha == 0) & (shadow == 0)
    result[untouched] = target[untouched].astype(np.uint8)
    return Image.fromarray(result)


class ScenePipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.runtime = InferenceRuntime(self.settings)
        self.segmentation = SegmentationService(self.runtime)
        self.depth = DepthService(self.runtime)
        self.lighting = LightingService()
        self.generation = GenerationService(self.runtime)

    def run(
        self,
        image: Image.Image,
        params: dict[str, Any],
        progress: Callable[[str, int], None],
    ) -> PipelineResult:
        started = time.perf_counter()
        original = image.convert("RGB")
        resized = original.resize(working_size(original.size, self.settings.generation_max_side), Image.Resampling.LANCZOS)
        settings = dict(params)
        if settings.get("seed") is None:
            settings["seed"] = secrets.randbelow(2**32)
        placement = settings.get("placement", {"x": 0.3, "y": 0.4, "width": 0.4, "height": 0.5})
        region, box = placement_mask(resized.size, placement)
        timings: dict[str, float] = {}

        def mark(stage: str, percent: int) -> float:
            progress(stage, percent)
            return time.perf_counter()

        try:
            stage_start = mark("segmentation", 5)
            scene = self.segmentation.analyze(resized, checkpoint=lambda: progress("segmentation", 10))
            self.segmentation.unload()
            timings["segmentation"] = round(time.perf_counter() - stage_start, 3)
            stage_start = mark("depth", 20)
            depth = self.depth.analyze(resized)
            self.depth.unload()
            timings["depth"] = round(time.perf_counter() - stage_start, 3)
            mark("lighting", 30)
            lighting = self.lighting.analyze(resized)
            protected, support_depth = occlusion_mask(scene, depth.values, region, box)
            edit = region & ~protected
            if edit.sum() < max(16, region.sum() * 0.1):
                raise ValueError("Placement is obscured by existing foreground; choose a clearer insertion region")
            mark("fusion", 35)
            fused = fuse_cues(scene.mask, depth.values, lighting.field)
            stage_start = mark("generation", 40)
            generated = self.generation.generate(resized, edit, fused, settings, progress)
            generation_metadata = dict(self.generation.last_metadata)
            self.generation.unload()
            timings["generation"] = round(time.perf_counter() - stage_start, 3)
            mark("object_segmentation", 82)
            inserted = self.segmentation.analyze(generated, checkpoint=lambda: progress("object_segmentation", 82), box=box)
            self.segmentation.unload()
            silhouette, silhouette_source = observed_object_mask(resized, generated, edit, inserted, settings["prompt"])
            if silhouette.sum() < max(16, edit.sum() * 0.005):
                raise ValueError("No isolated inserted object was detected; refusing to publish a rectangular background repaint")
            edge_width = 3 if "foreground isolated;" in silhouette_source else 5
            composite_mask = cv2.dilate(
                silhouette.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_width, edge_width))
            ).astype(bool) & edit
            mark("shadows", 86)
            shadow = create_shadow(
                resized,
                silhouette,
                lighting,
                opacity=float(settings.get("shadow_opacity", 0.3)),
                blur=float(settings.get("shadow_blur", 8.0)),
                protected_mask=protected,
            )
            mark("blending", 90)
            blended = blend_region(
                shadow.image, generated, composite_mask, color_method=str(settings.get("color_method", "none"))
            )
            output = restore_resolution(original, blended, composite_mask, shadow.alpha, protected)
            # Restore the exact normalized placement boundary at output scale.
            # Nearest-neighbor masks can round a working pixel past this boundary.
            full_region, _ = placement_mask(original.size, placement)
            full_shadow = cv2.resize(shadow.alpha, original.size, interpolation=cv2.INTER_LINEAR) >= 1 / 255
            keep = full_region | full_shadow
            output_array = np.asarray(output).copy()
            original_array = np.asarray(original)
            output_array[~keep] = original_array[~keep]
            output = Image.fromarray(output_array)
            mark("finalizing", 95)
            timings["total"] = round(time.perf_counter() - started, 3)
            depth_values = cv2.resize(depth.values, original.size, interpolation=cv2.INTER_LINEAR)
            return PipelineResult(
                image=output,
                segmentation=Image.fromarray(np.round(scene.mask * 255).astype(np.uint8)).resize(original.size, Image.Resampling.NEAREST),
                depth=Image.fromarray(np.round(depth_values * 65535).astype(np.uint16)),
                lighting=lighting.heatmap.resize(original.size, Image.Resampling.BILINEAR),
                metadata={
                    "seed": settings["seed"],
                    "original_size": list(original.size),
                    "working_size": list(resized.size),
                    "placement": placement,
                    "segmentation": scene.metadata,
                    "depth": depth.metadata,
                    "lighting": lighting.metadata,
                    "fusion_shape": list(fused.shape),
                    "generation": generation_metadata,
                    "insertion_support_inverse_depth": support_depth,
                    "protected_pixels_working": int(protected.sum()),
                    "object_mask_source": silhouette_source,
                    "object_mask_selection_version": 5,
                    "composite_pixels_working": int(composite_mask.sum()),
                    "shadow_model": "image-space contact and planar directional approximation",
                    "modified_pixels": int(np.any(output_array != original_array, axis=2).sum()),
                    "timings_seconds": timings,
                },
            )
        finally:
            self.segmentation.unload()
            self.depth.unload()
            self.generation.unload()
