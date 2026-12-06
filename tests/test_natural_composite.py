"""Offline regression checks; these do not certify generated-image realism."""
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.services.foreground import foreground_seed, select_foreground
from app.services.natural_blend import composite_object


def test_dark_material_is_not_cut_out_of_foreground():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    rgb = np.asarray(original).copy()
    mask = np.zeros((96, 96), bool)
    mask[30:70, 35:65] = True
    rgb[mask] = (200, 20, 20)
    rgb[30:40, 35:65] = (20, 10, 10)
    generated = Image.fromarray(rgb)
    region = np.zeros_like(mask)
    region[10:85, 10:85] = True
    seed, points, labels = foreground_seed(original, generated, region, "red mug")
    assert points and all(value == 1 for value in labels)
    segments = SimpleNamespace(segments=[SimpleNamespace(mask=region & ~mask, score=.99), SimpleNamespace(mask=mask, score=.9)])
    selected, _ = select_foreground(original, generated, region, segments, seed)
    assert np.array_equal(selected, mask)


def test_composite_preserves_background_protected_pixels_and_material():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    rgb = np.asarray(original).copy()
    mask = np.zeros((96, 96), bool)
    mask[30:70, 35:65] = True
    rgb[mask] = (200, 20, 20)
    region = np.zeros_like(mask)
    region[10:85, 10:85] = True
    protected = np.zeros_like(mask)
    protected[40:45, 40:45] = True
    result, _ = composite_object(original, original, Image.fromarray(rgb), mask, region, protected, np.full(mask.shape, .5))
    actual, expected = np.asarray(result), np.asarray(original)
    assert np.array_equal(actual[~region | protected], expected[~region | protected])
    assert np.array_equal(actual[55, 50], rgb[55, 50])


def test_unchanged_image_has_no_foreground_seed():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    seed, points, _ = foreground_seed(original, original, np.ones((96, 96), bool), "red mug")
    assert not seed.any()
    assert not points


def test_texture_repaint_is_not_published_without_sam_object():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    generated = Image.new("RGB", (96, 96), (100, 110, 130))
    region = np.zeros((96, 96), bool)
    region[10:85, 10:85] = True
    seed = np.zeros_like(region)
    seed[30:50, 30:50] = True
    mask, _ = select_foreground(original, generated, region, SimpleNamespace(segments=[]), seed)
    assert not mask.any()


def test_background_segment_cannot_become_an_object_by_clipping():
    original = Image.new("RGB", (96, 96))
    region = np.zeros((96, 96), bool)
    region[20:80, 20:80] = True
    background = np.zeros_like(region)
    background[0:65, 0:65] = True
    seed = np.zeros_like(region)
    seed[30:40, 30:40] = True
    mask, _ = select_foreground(original, original, region, SimpleNamespace(segments=[SimpleNamespace(mask=background,score=.99)]), seed)
    assert not mask.any()


def test_context_crop_contains_mask_and_respects_image_edges():
    from app.services.generation import context_box
    region = np.zeros((768, 768), bool)
    region[130:322, 117:272] = True
    left, top, right, bottom = context_box((768, 768), region)
    assert 0 <= left <= 117 < 272 <= right <= 768
    assert 0 <= top <= 130 < 322 <= bottom <= 768
    assert right-left == bottom-top == 384


def test_complete_pale_object_wins_over_colored_reflection_fragments():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    region = np.zeros((96, 96), bool)
    region[5:90, 5:90] = True
    complete = np.zeros_like(region)
    complete[20:70, 20:45] = True
    fragments = np.zeros_like(region)
    fragments[25:35, 55:65] = True
    fragments[45:55, 65:75] = True
    rgb = np.asarray(original).copy()
    rgb[complete] = (240, 240, 230)
    rgb[fragments] = (90, 40, 220)
    candidates = SimpleNamespace(segments=[
        SimpleNamespace(mask=fragments, score=.99),
        SimpleNamespace(mask=complete, score=.85),
    ])
    selected, _ = select_foreground(original, Image.fromarray(rgb), region, candidates, fragments)
    assert np.array_equal(selected, complete)


def test_complete_object_wins_over_equal_confidence_subpart():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    region = np.zeros((96, 96), bool)
    region[5:90, 5:90] = True
    complete = np.zeros_like(region)
    complete[20:70, 20:70] = True
    subpart = np.zeros_like(region)
    subpart[55:70, 20:70] = True
    rgb = np.asarray(original).copy()
    rgb[complete] = (40, 40, 40)
    candidates = SimpleNamespace(segments=[
        SimpleNamespace(mask=subpart, score=.9),
        SimpleNamespace(mask=complete, score=.9),
    ])
    selected, _ = select_foreground(original, Image.fromarray(rgb), region, candidates, subpart)
    assert np.array_equal(selected, complete)


def test_unchanged_contained_segment_is_rejected():
    original = Image.new("RGB", (96, 96), (170, 140, 100))
    region = np.zeros((96, 96), bool)
    region[5:90, 5:90] = True
    segment = np.zeros_like(region)
    segment[20:70, 20:45] = True
    selected, _ = select_foreground(original, original, region,
        SimpleNamespace(segments=[SimpleNamespace(mask=segment, score=.99)]), segment)
    assert not selected.any()


def test_shadow_extension_cannot_outrank_intact_object_and_stem():
    import cv2
    original = Image.new("RGB", (128, 128), (180, 175, 165))
    region = np.zeros((128, 128), bool)
    region[5:123, 5:123] = True
    body = np.zeros((128, 128), np.uint8)
    cv2.ellipse(body, (58, 57), (20, 27), 0, 0, 360, 1, -1)
    core = body.astype(bool)
    stem = np.zeros_like(core)
    stem[21:46, 57:60] = True
    clean = core | stem
    cast = np.zeros_like(body)
    cv2.ellipse(cast, (70, 87), (25, 12), 0, 0, 360, 1, -1)
    rgb = np.asarray(original).copy()
    rgb[cast.astype(bool)] = (90, 87, 82)
    rgb[core] = (190, 20, 20)
    rgb[stem] = (65, 32, 16)
    dirty = (core | cast.astype(bool)) & ~stem
    candidates = SimpleNamespace(segments=[
        SimpleNamespace(mask=dirty, score=.96),
        SimpleNamespace(mask=clean, score=.91),
    ])
    selected, _ = select_foreground(original, Image.fromarray(rgb), region, candidates, core & ~stem)
    assert selected[24, 58]  # stem above the fruit
    assert selected[40, 58]  # no slit through the fruit
    assert not selected[90, 80]  # cast shadow is not opaque material
    assert np.array_equal(selected, clean)


def test_shadow_transfers_illumination_without_repainting_surface():
    original = Image.new("RGB", (96, 96), (180, 150, 120))
    rgb = np.asarray(original).copy()
    mask = np.zeros((96, 96), bool)
    mask[30:60, 35:65] = True
    rgb[mask] = (200, 20, 20)
    rgb[60:75, 35:75] = (35, 35, 40)
    region = np.zeros_like(mask)
    region[10:85, 10:85] = True
    result, _ = composite_object(original, original, Image.fromarray(rgb), mask, region,
                                 np.zeros_like(mask), np.full(mask.shape, .5))
    pixel = np.asarray(result)[61, 50].astype(float)
    ratios = pixel / np.array([180, 150, 120])
    assert ratios.max() - ratios.min() < .015
    assert pixel[0] < 160  # grounded contact, not an unchanged pale gap
    no_shadow, _ = composite_object(original, original, Image.fromarray(rgb), mask, region,
                                    np.zeros_like(mask), np.full(mask.shape, .5), opacity=0)
    assert np.array_equal(np.asarray(no_shadow)[~mask], np.asarray(original)[~mask])
