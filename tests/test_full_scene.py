"""Full-frame generation must not preserve or condition on source pixels."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.services.pipeline import ScenePipeline


def test_full_scene_uses_neutral_full_mask_and_analyzes_new_image(settings):
    pipeline = ScenePipeline(settings)
    seen = []
    def generate(image, mask, cues, params, progress):
        assert np.all(np.asarray(image) == 128)
        assert mask.all() and cues is None
        assert params["strength"] == 1 and params["controlnet_conditioning_scale"] == 0
        seen.append("generate")
        return Image.new("RGB", image.size, "green")
    def analyze(image, **kwargs):
        assert image.getpixel((0, 0)) == (0, 128, 0)
        seen.append("analyze_generated")
        return SimpleNamespace(mask=np.ones((image.height, image.width)), metadata={})
    pipeline.generation = SimpleNamespace(generate=generate, last_metadata={}, unload=lambda: None)
    pipeline.segmentation = SimpleNamespace(analyze=analyze, unload=lambda: None)
    pipeline.depth = SimpleNamespace(analyze=lambda image: SimpleNamespace(values=np.full((image.height, image.width), .5), metadata={}), unload=lambda: None)
    progress = []
    result = pipeline.run(Image.new("RGB", (128, 96), "red"), {"mode": "full_scene", "prompt": "a kitchen", "seed": 42}, lambda *args: progress.append(args))
    assert result.image.size == (128, 96)
    assert result.image.getpixel((0, 0)) == (0, 128, 0)  # No insertion-region clipping.
    assert result.image.getpixel((127, 95)) == (0, 128, 0)
    assert seen == ["generate", "analyze_generated"]
    assert result.metadata["source_pixels_used"] is False
    assert result.metadata["mode"] == "full_scene"
    assert len(pipeline._scene_cache) == 1


def test_full_scene_unloads_models_on_failure(settings):
    pipeline = ScenePipeline(settings)
    unloaded = []
    def fail(*args): raise RuntimeError("inference failed")
    pipeline.generation = SimpleNamespace(generate=fail, unload=lambda: unloaded.append("generation"))
    pipeline.segmentation = SimpleNamespace(unload=lambda: unloaded.append("segmentation"))
    pipeline.depth = SimpleNamespace(unload=lambda: unloaded.append("depth"))
    with pytest.raises(RuntimeError, match="inference failed"):
        pipeline.run(Image.new("RGB", (64, 64)), {"mode": "full_scene", "prompt": "a kitchen"}, lambda *args: None)
    assert set(unloaded) == {"generation", "segmentation", "depth"}


def test_direction_retry_is_bounded_and_records_actual_seed(settings, monkeypatch):
    from app.services import spatial
    pipeline = ScenePipeline(settings)
    seeds=[]
    def generate(image,mask,cues,params,progress):
        seeds.append(params['seed'])
        return Image.new('RGB',image.size,'green')
    pipeline.generation=SimpleNamespace(generate=generate,last_metadata={},unload=lambda:None)
    pipeline.segmentation=SimpleNamespace(analyze=lambda im,**kw:SimpleNamespace(mask=np.ones((im.height,im.width)),metadata={}),unload=lambda:None)
    pipeline.depth=SimpleNamespace(analyze=lambda im:SimpleNamespace(values=np.full((im.height,im.width),.5),metadata={}),unload=lambda:None)
    checks=iter([{'status':'mismatch','checks':[{'status':'mismatch'}]}, {'status':'passed','checks':[{'status':'passed'}]}])
    monkeypatch.setattr(spatial,'verify',lambda *args:next(checks))
    result=pipeline.run(Image.new('RGB',(64,64)),{'mode':'full_scene','prompt':'a window on the left','seed':42},lambda *a:None)
    assert seeds==[42,43]
    assert result.metadata['seed']==43
    assert result.metadata['spatial_check']['status']=='passed'
    assert len(result.metadata['spatial_check']['attempts'])==2
