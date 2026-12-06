"""Real numeric processing and inference contracts, without model downloads."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from app.services.blending import blend_region, color_match, inward_feather
from app.services.depth import DepthResult, normalize_depth
from app.services.fusion import depth_control_image, fuse_cues
from app.services.generation import GenerationService
from app.services.lighting import LightingService
from app.services.pipeline import (
    ScenePipeline,
    occlusion_mask,
    observed_object_mask,
    placement_mask,
    restore_resolution,
    working_size,
)
from app.services.runtime import InferenceRuntime
from app.services.segmentation import Segment, SegmentationResult, SegmentationService, select_segments
from app.services.shadow import create_shadow


def test_depth_normalization_is_finite_monotonic_and_handles_constant() -> None:
    ramp = np.arange(256, dtype=np.float32).reshape(16, 16)
    result = normalize_depth(ramp)
    assert result.min() == 0 and result.max() == 1
    assert np.all(np.diff(result.flatten()) >= 0)
    assert np.array_equal(normalize_depth(np.ones((16, 16))), np.zeros((16, 16)))


def test_depth_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        normalize_depth(np.array([[np.nan]]))


def test_lighting_handles_uniform_scene_without_inventing_direction() -> None:
    result = LightingService().analyze(Image.new("RGB", (48, 48), "gray"))
    assert result.direction == (0, 0)
    assert result.confidence == 0
    assert 0 <= result.ambient <= 1
    assert result.field.shape == (48, 48, 3)
    json.dumps(result.metadata, allow_nan=False)


@pytest.mark.parametrize("box", [None, (16, 12, 48, 36)])
def test_sam2_adapter_uses_actual_processor_and_mask_postprocessing(settings, box):
    import torch
    from transformers import Sam2ImageProcessorFast, Sam2Processor

    service = SegmentationService(InferenceRuntime(settings))
    service.processor = Sam2Processor(Sam2ImageProcessorFast(size={"height": 64, "width": 64}))
    calls = []

    class ModelBoundary:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            key = "input_boxes" if box is not None else "input_points"
            count = kwargs[key].shape[1]
            masks = torch.full((1, count, 3, 16, 16), -8.0)
            masks[:, :, 1, 4:12, 4:12] = 8.0
            scores = torch.tensor([0.2, 0.95, 0.3]).expand(1, count, 3)
            return SimpleNamespace(
                pred_masks=masks, iou_scores=scores,
                image_embeddings=(torch.zeros((1, 1, 4, 4)),),
            )

    service.model = ModelBoundary()
    result = service.analyze(Image.new("RGB", (64, 48), "gray"), box=box)
    assert result.mask.shape == (48, 64)
    assert result.mask.max() > 0.9
    assert len(calls) == (1 if box else 6)
    assert "pixel_values" in calls[0]
    assert all("image_embeddings" in call for call in calls[1:])
    assert len(result.segments) == 1


def test_generation_loader_selects_existing_fp16_checkpoint_filenames(settings, monkeypatch):
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline

    calls = {}
    control = SimpleNamespace(config=SimpleNamespace(conditioning_channels=3, in_channels=4))

    class PipelineBoundary:
        unet = SimpleNamespace(config=SimpleNamespace(in_channels=9))

        def enable_vae_slicing(self):
            calls["slicing"] = True

        def enable_vae_tiling(self):
            calls["tiling"] = True

        def set_progress_bar_config(self, **kwargs):
            calls["progress_bar"] = kwargs

        def to(self, device):
            calls["device"] = device

    def load_control(model_id, **kwargs):
        calls["control"] = (model_id, kwargs)
        return control

    def load_pipeline(model_id, **kwargs):
        calls["inpaint"] = (model_id, kwargs)
        return PipelineBoundary()

    monkeypatch.setattr(ControlNetModel, "from_pretrained", load_control)
    monkeypatch.setattr(StableDiffusionXLControlNetInpaintPipeline, "from_pretrained", load_pipeline)
    runtime = InferenceRuntime(settings.model_copy(update={"device": "cpu"}))
    monkeypatch.setattr(runtime, "model_path", lambda model_id: model_id)
    service = GenerationService(runtime)
    service.load(use_controlnet=True)
    assert calls["control"][1]["variant"] == "fp16"
    assert calls["inpaint"][1]["variant"] == "fp16"
    assert calls["inpaint"][1]["torch_dtype"] == torch.float32
    assert calls["inpaint"][1]["controlnet"] is control
    assert calls["device"] == "cpu"


def test_empty_optional_hub_token_is_anonymous(settings):
    runtime = InferenceRuntime(settings.model_copy(update={"hf_token": ""}))
    assert runtime.pretrained_options()["token"] is None


def test_lighting_detects_brightness_gradient() -> None:
    ramp = np.repeat(np.linspace(10, 245, 96).astype(np.uint8)[None], 64, axis=0)
    result = LightingService().analyze(Image.fromarray(np.repeat(ramp[:, :, None], 3, axis=2)))
    assert result.direction[0] > 0.9
    assert abs(result.direction[1]) < 0.05


def test_fusion_preserves_five_cues_but_controlnet_receives_rgb_depth() -> None:
    pytest.importorskip("torch")
    segmentation = np.ones((16, 24), dtype=np.float32)
    depth = np.full((16, 24), 0.5, dtype=np.float32)
    lighting = np.zeros((16, 24, 3), dtype=np.float32)
    fused = fuse_cues(segmentation, depth, lighting)
    assert tuple(fused.shape) == (1, 5, 16, 24)
    condition = np.asarray(depth_control_image(fused))
    assert condition.shape == (16, 24, 3)
    assert np.all(condition == 128)
    assert np.all(fused.numpy()[0, 0] == 1)


def test_fusion_rejects_mismatched_maps() -> None:
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="dimensions"):
        fuse_cues(np.zeros((8, 8)), np.zeros((4, 4)), np.zeros((8, 8, 3)))


def test_segmentation_deduplicates_without_losing_distinct_objects() -> None:
    first = np.zeros((48, 48), dtype=bool)
    first[2:20, 2:20] = True
    second = np.zeros_like(first)
    second[26:44, 26:44] = True
    result = select_segments([Segment(first, 0.9), Segment(first.copy(), 0.8), Segment(second, 0.85)], first.shape)
    assert len(result.segments) == 2
    assert result.mask[10, 10] == pytest.approx(0.9)
    json.dumps(result.metadata, allow_nan=False)


@pytest.mark.parametrize("size", [(4032, 3024), (64, 128), (256, 2048), (997, 501)])
def test_working_dimensions_are_bounded_and_divisible_by_eight(size: tuple[int, int]) -> None:
    width, height = working_size(size, 1024)
    assert max(width, height) <= 1024
    assert width % 8 == 0 and height % 8 == 0


def test_placement_rejects_out_of_image_and_limits_region() -> None:
    mask, box = placement_mask((100, 80), {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5})
    assert box == (25, 20, 75, 60)
    assert mask.sum() == 2000
    with pytest.raises(ValueError, match="bounds"):
        placement_mask((100, 80), {"x": 0.9, "y": 0, "width": 0.2, "height": 0.5})


def test_occlusion_preserves_near_object_crossing_insertion_boundary() -> None:
    region, box = placement_mask((100, 100), {"x": 0.3, "y": 0.2, "width": 0.4, "height": 0.6})
    foreground = np.zeros_like(region)
    foreground[10:60, 20:40] = True
    depth = np.full(region.shape, 0.2, dtype=np.float32)
    depth[foreground] = 0.85
    segmentation = select_segments([Segment(foreground, 0.99)], region.shape)
    protected, support = occlusion_mask(segmentation, depth, region, box)
    assert support == pytest.approx(0.2)
    assert protected[30, 35]
    assert not protected[75, 65]


def test_shadow_has_bounded_opacity_and_excludes_object_and_foreground() -> None:
    image = Image.new("RGB", (128, 128), (190, 170, 150))
    mask = np.zeros((128, 128), dtype=bool)
    mask[30:90, 50:75] = True
    protected = np.zeros_like(mask)
    protected[:, 80:] = True
    lighting = LightingService().analyze(image)
    lighting.direction, lighting.confidence = (-0.7, -0.7), 0.9
    shadow = create_shadow(image, mask, lighting, 0.6, 4, protected)
    assert 0 < shadow.alpha.max() <= 0.6
    assert not shadow.alpha[mask].any()
    assert not shadow.alpha[protected].any()
    assert int((shadow.alpha > 0).sum()) < 500
    assert not shadow.alpha[:80].any()
    unchanged = shadow.alpha == 0
    assert np.array_equal(np.asarray(shadow.image)[unchanged], np.asarray(image)[unchanged])


@pytest.mark.parametrize("method", ["lab", "histogram", "none"])
def test_color_matching_never_modifies_background(method: str) -> None:
    source = np.full((64, 64, 3), [180, 60, 90], dtype=np.uint8)
    target = np.full_like(source, [75, 100, 115])
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:44, 20:44] = True
    result = color_match(source, target, mask, method)
    assert np.array_equal(result[~mask], source[~mask])


def test_poisson_and_feathering_preserve_every_outside_pixel() -> None:
    rng = np.random.default_rng(11)
    original = rng.integers(20, 180, (80, 96, 3), dtype=np.uint8)
    generated = original.copy()
    generated[20:60, 25:70] = [200, 50, 60]
    mask = np.zeros((80, 96), dtype=bool)
    mask[20:60, 25:70] = True
    result = np.asarray(blend_region(Image.fromarray(original), Image.fromarray(generated), mask, "none"))
    assert np.array_equal(result[~mask], original[~mask])
    assert np.any(result[mask] != original[mask])
    assert np.all(inward_feather(mask)[~mask] == 0)


def test_object_refinement_discards_a_diffusion_shadow_inside_sam_mask() -> None:
    """A SAM box mask can include a broad rendered shadow with the foreground."""
    original = np.full((128, 128, 3), [172, 142, 105], dtype=np.uint8)
    generated = original.copy()
    region = np.zeros((128, 128), dtype=bool)
    region[20:112, 24:108] = True
    ellipse = np.zeros_like(region, dtype=np.uint8)
    cv2.ellipse(ellipse, (64, 57), (18, 34), 0, 0, 360, 1, -1)
    object_mask = ellipse.astype(bool)
    shadow_mask = np.zeros_like(region)
    shadow_mask[78:105, 42:98] = True
    generated[object_mask] = [225, 35, 30]
    generated[shadow_mask] = [115, 110, 105]
    observed = object_mask | shadow_mask
    segmentation = SegmentationResult(
        observed.astype(np.float32), [Segment(observed, 0.98)], {"count": 1}
    )

    refined, source = observed_object_mask(
        Image.fromarray(original), Image.fromarray(generated), region, segmentation, "a red vase"
    )

    assert "generated shadow discarded" in source
    assert refined[57, 64]
    assert not refined[100, 90]
    assert refined.sum() < observed.sum() * 0.65


def test_red_prompt_rejects_a_dark_shadow_without_a_red_object() -> None:
    original = np.full((96, 96, 3), [172, 142, 105], dtype=np.uint8)
    generated = original.copy()
    region = np.zeros((96, 96), dtype=bool)
    region[15:80, 15:80] = True
    shadow = np.zeros_like(region)
    shadow[38:72, 28:65] = True
    generated[shadow] = [45, 40, 38]
    segmentation = SegmentationResult(shadow.astype(np.float32), [Segment(shadow, 0.9)], {"count": 1})
    selected, reason = observed_object_mask(
        Image.fromarray(original), Image.fromarray(generated), region, segmentation, "a red vase"
    )
    assert selected.sum() == 0
    assert "no red object" in reason


def test_red_object_excludes_connected_reddish_brown_shadow() -> None:
    original = np.full((128, 128, 3), [185, 150, 115], dtype=np.uint8)
    generated = original.copy()
    region = np.zeros((128, 128), dtype=bool)
    region[15:112, 20:108] = True
    body = np.zeros(region.shape, dtype=np.uint8)
    cv2.ellipse(body, (63, 64), (20, 30), 0, 0, 360, 1, -1)
    generated[body.astype(bool)] = [175, 42, 30]
    shadow = np.zeros(region.shape, dtype=np.uint8)
    cv2.ellipse(shadow, (75, 102), (29, 12), 0, 0, 360, 1, -1)
    generated[shadow.astype(bool)] = [68, 45, 35]
    candidate = (body | shadow).astype(bool)
    segmentation = SegmentationResult(
        candidate.astype(np.float32), [Segment(candidate, 0.9)], {"count": 1}
    )
    selected, reason = observed_object_mask(
        Image.fromarray(original), Image.fromarray(generated), region, segmentation, "a red vase"
    )
    assert selected[64, 63], (reason, int(selected.sum()))
    assert not selected[102, 96]
    assert not selected[110, 75]


def test_red_object_recovers_black_opening_that_sam_omitted() -> None:
    original = np.full((128, 128, 3), [172, 142, 105], dtype=np.uint8)
    generated = original.copy()
    region = np.zeros((128, 128), dtype=bool)
    region[15:110, 20:108] = True
    body = np.zeros(region.shape, dtype=np.uint8)
    cv2.ellipse(body, (64, 65), (21, 26), 0, 0, 360, 1, -1)
    body[31:65, 56:73] = 1
    generated[body.astype(bool)] = [180, 25, 22]
    cv2.ellipse(generated, (64, 31), (9, 4), 0, 0, 360, (5, 3, 3), -1)
    candidate = body.astype(bool)
    segmentation = SegmentationResult(
        candidate.astype(np.float32), [Segment(candidate, 0.9)], {"count": 1}
    )
    selected, _ = observed_object_mask(
        Image.fromarray(original), Image.fromarray(generated), region, segmentation, "a red vase"
    )
    assert selected[29, 64]
    assert selected[31, 72]
    assert selected[65, 64]
    assert not selected[100, 90]


def test_non_vessel_red_object_keeps_its_dark_rectangular_base() -> None:
    original = np.full((128, 128, 3), [172, 142, 105], dtype=np.uint8)
    generated = original.copy()
    region = np.zeros((128, 128), dtype=bool)
    region[15:110, 20:108] = True
    generated[30:70, 45:80] = [175, 42, 30]
    generated[70:88, 45:80] = [70, 50, 45]
    candidate = np.zeros_like(region)
    candidate[30:88, 45:80] = True
    segmentation = SegmentationResult(
        candidate.astype(np.float32), [Segment(candidate, 0.9)], {"count": 1}
    )
    selected, _ = observed_object_mask(
        Image.fromarray(original), Image.fromarray(generated), region, segmentation, "a red suitcase"
    )
    assert selected[50, 60]
    assert selected[84, 60]


def test_resolution_restoration_preserves_fine_background_detail() -> None:
    rng = np.random.default_rng(8)
    pixels = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    edited = Image.new("RGB", (32, 32), "red")
    edit = np.zeros((32, 32), dtype=bool)
    edit[8:24, 8:24] = True
    result = np.asarray(restore_resolution(original, edited, edit, np.zeros((32, 32), np.float32), np.zeros_like(edit)))
    assert np.array_equal(result[:32], pixels[:32])
    assert np.array_equal(result[:, :32], pixels[:, :32])
    assert result[64, 64, 0] > 200


def test_generation_low_steps_strength_still_runs_and_passes_three_channels(settings) -> None:
    pytest.importorskip("torch")
    service = GenerationService(InferenceRuntime(settings))
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        kwargs["callback_on_step_end"](None, 0, None, {"latents": None})
        return SimpleNamespace(images=[kwargs["image"]])

    service.pipeline = fake_pipeline
    service.controlnet_enabled = True
    image = Image.new("RGB", (32, 32), "gray")
    fused = fuse_cues(np.zeros((32, 32)), np.zeros((32, 32)), np.zeros((32, 32, 3)))
    events = []
    service.generate(image, np.ones((32, 32), bool), fused, {"prompt": "a vase", "seed": 2, "steps": 1, "strength": 0.1, "controlnet_conditioning_scale": .5}, lambda *item: events.append(item))
    assert captured["num_inference_steps"] == 10
    assert captured["control_image"].mode == "RGB"
    assert service.last_metadata["denoising_steps"] == 1
    assert events[-1] == ("generation", 80)


def test_pipeline_cancellation_releases_models(settings, monkeypatch) -> None:
    pipeline = ScenePipeline(settings)
    released = []
    for name in ("segmentation", "depth", "generation"):
        monkeypatch.setattr(getattr(pipeline, name), "unload", lambda name=name: released.append(name))

    def cancelled(*args):
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        pipeline.run(Image.new("RGB", (128, 128)), {"prompt": "a vase"}, cancelled)
    assert set(released) == {"segmentation", "depth", "generation"}


def test_pipeline_contract_runs_cv_and_keeps_background_exact(settings, monkeypatch) -> None:
    pytest.importorskip("torch")
    pipeline = ScenePipeline(settings)
    width, height = 128, 96
    original = Image.new("RGB", (width, height), (90, 110, 120))
    scene = SegmentationResult(np.zeros((height, width), np.float32), [], {"count": 0})
    depth = DepthResult(np.zeros((height, width), np.float32), Image.new("I;16", original.size), {"convention": "inverse depth"})
    scene_calls = []
    def segment(image, **kwargs):
        if kwargs.get("box") is None:
            scene_calls.append(image)
            return scene
        # The model boundary returns a detected object. Missing detections are
        # deliberately rejected by the production pipeline, not manufactured.
        mask = np.asarray(image)[..., 0] > 180
        return SegmentationResult(mask.astype(np.float32), [Segment(mask, .95)], {})
    monkeypatch.setattr(pipeline.segmentation, "analyze", segment)
    monkeypatch.setattr(pipeline.depth, "analyze", lambda *args: depth)

    def generated(image, mask, fused, params, progress):
        pixels = np.asarray(image).copy()
        ellipse = np.zeros(mask.shape, dtype=np.uint8)
        cv2.ellipse(ellipse, (width // 2, height // 2), (width // 7, height // 5), 0, 0, 360, 1, -1)
        pixels[ellipse.astype(bool) & mask] = [210, 60, 50]
        return Image.fromarray(pixels)

    monkeypatch.setattr(pipeline.generation, "generate", generated)
    params = {"prompt": "a red vase", "seed": 9, "placement": {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5}, "shadow_opacity": 0, "color_method": "none"}
    events = []
    result = pipeline.run(original, params, lambda *event: events.append(event))
    mask, _ = placement_mask(original.size, params["placement"])
    assert result.image.size == original.size
    assert np.array_equal(np.asarray(result.image)[~mask], np.asarray(original)[~mask])
    assert result.metadata["fusion_shape"] == [1, 5, height, width]
    assert result.metadata["modified_pixels"] > 0
    assert result.depth.mode == "I;16"
    assert events[-1] == ("finalizing", 95)
    json.dumps(result.metadata, allow_nan=False)
    again = pipeline.run(original, params, lambda *event: None)
    assert len(scene_calls) == 1
    assert again.metadata["scene_cache_hit"]
    assert np.array_equal(np.asarray(result.image), np.asarray(again.image))
