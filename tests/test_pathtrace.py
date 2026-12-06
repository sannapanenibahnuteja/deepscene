import io
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from desktop.pathtrace import RenderCancelled, composite_render, render_object, validate_glb


def glb(tmp_path, document):
    payload = json.dumps(document).encode()
    payload += b" "*((-len(payload))%4)
    data = struct.pack("<4sII", b"glTF", 2, len(payload)+20)+struct.pack("<I4s", len(payload), b"JSON")+payload
    path = tmp_path/"test.glb"
    path.write_bytes(data)
    return path


def test_accept_self_contained_glb_and_reject_external_dependencies(tmp_path):
    path = glb(tmp_path, {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}]})
    assert validate_glb(path) == path
    path = glb(tmp_path, {"asset": {"version": "2.0"}, "images": [{"uri": "../../private.png"}]})
    with pytest.raises(ValueError, match="Embed"):
        validate_glb(path)
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError):
        validate_glb(path)


def test_compositing_preserves_background_and_real_alpha():
    source = Image.new("RGB", (100, 100), "white")
    rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
    result = composite_render(source, rgba, [.2, .2, .6, .6])
    assert result.getpixel((50, 50)) == (255, 127, 127)
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert result.getpixel((19, 50)) == (255, 255, 255)
    assert result.getpixel((80, 50)) == (255, 255, 255)
    assert source.getpixel((50, 50)) == (255, 255, 255)


def test_cancel_terminates_renderer_and_cleans_temp_folder(tmp_path, monkeypatch):
    from desktop import pathtrace
    path = glb(tmp_path, {"asset": {"version": "2.0"}})
    executable = tmp_path/"blender.exe"
    executable.touch()
    calls = []
    config_paths = []
    class Process:
        returncode = None
        def __init__(self, args, **kwargs):
            config_paths.append(Path(args[-1]))
            assert "--disable-autoexec" in args
            assert "shell" not in kwargs
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -1; calls.append("terminate")
        def wait(self, **kwargs): return self.returncode
    monkeypatch.setattr(pathtrace.subprocess, "Popen", Process)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(RenderCancelled):
        render_object(Image.new("RGB", (100, 100)), path, [.2, .2, .5, .5], {}, executable, cancelled, lambda *args: None)
    assert calls == ["terminate"]
    assert not config_paths[0].parent.exists()
