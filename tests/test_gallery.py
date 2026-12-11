"""Gallery interaction and local job lifecycle regressions; no AI-quality claims."""
import io
import gc
import sys
import time
from types import SimpleNamespace

import pytest
from PIL import Image

if sys.platform != "win32":
    pytest.skip("Windows desktop tests", allow_module_level=True)

from desktop import app
from desktop.studio3 import GalleryStudio, moved_box, resized_box


@pytest.fixture
def studio(monkeypatch):
    gc.collect()
    window = GalleryStudio()
    # Existing lifecycle tests accept the separate compatibility confirmation.
    monkeypatch.setattr(window, "check_scene_context", window.submit_after_context)
    window.update()
    yield window
    window.destroy()


def pump(window, predicate):
    deadline = time.monotonic()+5
    while not predicate() and time.monotonic() < deadline:
        window.update()
        time.sleep(.02)
    assert predicate()


def test_placement_stays_in_image_and_rejects_invalid_resize():
    assert moved_box([.3, .4, .4, .5], 1, -1) == [.6, 0, .4, .5]
    assert resized_box((.8, .8), (.2, .3)) == pytest.approx([.2, .3, .6, .5])
    assert resized_box((0, 0), (1, 1)) is None
    assert resized_box((.2, .2), (.201, .5)) is None


def test_drag_and_zoom_use_image_coordinates(studio):
    studio.source = Image.new("RGB", (640, 480), "white")
    studio.render()
    def point(x, y):
        ox, oy, w, h = studio.display_rect
        return SimpleNamespace(x=ox+x*w, y=oy+y*h)
    # Move inside; clamp the whole box, not just its origin.
    studio.begin_box(point(.5, .6))
    studio.end_box(point(.95, .95))
    assert studio.placement == pytest.approx([.6, .5, .4, .5])
    studio.change_zoom(2)
    studio.begin_box(point(.6, .5))
    studio.end_box(point(.5, .4))
    assert studio.placement == pytest.approx([.5, .4, .5, .6])
    before = list(studio.placement)
    studio.busy = True
    studio.nudge(.1, 0)
    assert studio.placement == before


def test_compare_is_preview_only(studio):
    studio.source = Image.new("RGB", (640, 480), "white")
    studio.result = Image.new("RGB", (640, 480), "red")
    original_bytes = studio.result.tobytes()
    studio.wipe_changed("25")
    assert studio.view_mode == "compare"
    assert studio.split == .25
    assert studio.result.tobytes() == original_bytes
    studio.set_view("original")
    assert studio.show_original


def test_submit_history_reuse_and_export(studio, monkeypatch, tmp_path):
    png = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(png, format="PNG")
    calls = []
    receipt = {"result_metadata": {"seed": 42, "quality": "detail", "insertion_support_inverse_depth": .6,
               "lighting": {"direction_xy": [-1, 0], "direction_confidence": .2}}}
    def call(path, data=None, **kwargs):
        calls.append((path, data))
        if path.endswith("/status"):
            return {"status": "completed", "stage": "completed", "progress": 100}
        if path.endswith("/result"):
            return png.getvalue()
        return receipt
    studio.api = SimpleNamespace(upload=lambda data: {"job_id": "gallery-test"}, call=call)
    studio.ready = studio.connected = True
    studio.source = Image.new("RGB", (64, 64), "white")
    studio.seed.insert(0, "42")
    studio.submit()
    assert studio.prompt.cget("state") == "disabled"
    studio.submit()  # Cannot enqueue twice while busy.
    pump(studio, lambda: not studio.busy)
    assert len([c for c in calls if c[0] == "/image/generate"]) == 1
    assert calls[0][1]["seed"] == 42
    assert calls[0][1]["quality"] == "detail"
    assert studio.view_mode == "result"
    assert len(studio.history) == 1
    assert "20%" in studio.context_text.get("1.0", "end")
    assert studio.prompt.cget("state") == "normal"
    studio.wipe_changed("30")
    destination = tmp_path / "export.png"
    monkeypatch.setattr(app.filedialog, "asksaveasfilename", lambda **kwargs: str(destination))
    studio.save_image()
    assert destination.read_bytes() == png.getvalue()  # Exports result, never the wipe preview.
    assert destination.with_suffix(".png.json").is_file()
    studio.reuse_result()
    assert studio.source.getpixel((0, 0)) == (255, 0, 0)
    assert studio.result is None and studio.receipt is None
    studio.restore_history(0)
    assert studio.source.getpixel((0, 0)) == (255, 255, 255)
    assert studio.result_bytes == png.getvalue()
    assert studio.seed.get() == "42"


def test_failed_job_never_enters_history(studio):
    studio.source = Image.new("RGB", (64, 64), "white")
    studio.busy = True
    studio.got_result(None, RuntimeError("No isolated object detected"))
    assert not studio.busy
    assert not studio.history
    assert studio.save.cget("state") == "disabled"


def test_generate_button_guides_startup_signin_and_image_selection(studio, monkeypatch):
    calls = []
    monkeypatch.setattr(studio, "start_backend", lambda: calls.append("start"))
    monkeypatch.setattr(studio, "auth_dialog", lambda: calls.append("signin"))
    monkeypatch.setattr(studio, "open_image", lambda: calls.append("image"))
    assert studio.generate.cget("state") == "normal"
    assert "Start backend" in studio.generate.cget("text")
    studio.generate.invoke()
    studio.ready = True
    studio.update_buttons()
    studio.animate()
    assert "Sign in" in studio.generate.cget("text")
    studio.generate.invoke()
    studio.connected = True
    studio.update_buttons()
    assert "Open a scene" in studio.generate.cget("text")
    studio.generate.invoke()
    assert calls == ["start", "signin", "image"]
    studio.starting = True
    studio.update_buttons()
    studio.submit()
    assert calls == ["start", "signin", "image"]
    assert studio.generate.cget("state") == "disabled"


def test_seed_rejects_prompt_text_and_accepts_blank_or_uint32(studio):
    studio.seed.insert(0, "A sunlit living room")
    assert studio.seed.get() == ""
    assert "prompt box" in studio.generation_notice.cget("text")
    studio.seed.insert(0, "4294967295")
    assert studio.seed.get() == "4294967295"
    studio.seed.delete(0, "end")
    studio.seed.insert(0, "4294967296")
    assert studio.seed.get() == ""
    studio.seed.insert(0, "42")
    assert studio.seed.get() == "42"


def test_full_scene_generates_without_upload_and_can_become_insertion_scene(studio):
    png = io.BytesIO()
    Image.new("RGB", (1024, 768), "green").save(png, "PNG")
    calls = []
    def upload(data):
        canvas = Image.open(io.BytesIO(data))
        assert canvas.size == (1024, 768)
        assert canvas.getpixel((0, 0)) == (128, 128, 128)
        return {"job_id": "new-scene"}
    def call(path, data=None, **kwargs):
        calls.append((path, data))
        if path.endswith("/status"):
            return {"status": "completed", "stage": "completed", "progress": 100}
        if path.endswith("/result"):
            return png.getvalue()
        return {"result_metadata": {"mode": "full_scene", "seed": 42}}
    studio.api = SimpleNamespace(upload=upload, call=call)
    studio.ready = studio.connected = True
    studio.creation_mode.set("Full scene")
    studio.change_creation_mode()
    assert studio.source is None and studio.generate.cget("state") == "normal"
    studio.submit()
    pump(studio, lambda: not studio.busy)
    assert calls[0][1]["mode"] == "full_scene"
    assert "Entire frame generated" in studio.context_text.get("1.0", "end")
    studio.reuse_result()
    assert studio.creation_mode.get() == "Add object"
    assert studio.source.getpixel((0, 0)) == (0, 128, 0)


def test_3d_mode_without_docker_auth_uses_renderer_and_restores_settings(studio, monkeypatch, tmp_path):
    from desktop import pathtrace
    png = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(png, "PNG")
    studio.source = Image.new("RGB", (64, 64), "white")
    studio.model_path = tmp_path/"object.glb"
    studio.blender_path = tmp_path/"blender.exe"
    receipt = {"result_metadata": {"mode": "path_traced_3d", "renderer": "Blender Cycles",
                "device": "OPTIX", "samples": 64, "max_bounces": 8, "mesh_objects": 2,
                "vertices": 100, "model_file": "object.glb", "settings": {"rotation": -25}}}
    def render(source, model, placement, settings, executable, cancel, progress):
        assert settings["bounces"] == 8 and settings["samples"] == 64
        progress("Path tracing", 55)
        return png.getvalue(), receipt
    monkeypatch.setattr(pathtrace, "render_object", render)
    studio.update_buttons()
    assert not studio.ready and not studio.connected
    assert studio.render_button.cget("state") == "normal"
    studio.submit_render()
    assert studio._rendering and studio.busy
    pump(studio, lambda: not studio.busy)
    assert not studio._rendering and studio.job is None
    assert "TRUE 3D RENDER" in studio.context_text.get("1.0", "end")
    studio.render_values["rotation"].set(90)
    studio.restore_history(0)
    assert studio.render_values["rotation"].get() == -25


def test_cancel_and_expired_session_retain_safe_controls(studio, monkeypatch):
    calls = []
    studio.api = SimpleNamespace(call=lambda path, **kwargs: calls.append((path, kwargs)))
    studio.busy, studio.job = True, "gallery-job"
    monkeypatch.setattr(app.messagebox, "askyesno", lambda *args: True)
    studio.cancel()
    pump(studio, lambda: not studio.busy)
    assert calls == [("/jobs/gallery-job", {"method": "DELETE"})]
    def expired(*args):
        raise app.APIError("Expired", 401)
    studio.api = SimpleNamespace(call=expired)
    studio.ready = studio.connected = studio.busy = True
    studio.job = "resumable-job"
    studio.poll()
    pump(studio, lambda: not studio.busy)
    assert studio.resume_pending and not studio.connected
    assert studio.signin.cget("state") == "normal"

def test_side_buttons_are_viewer_coordinates_and_preserve_height(studio):
    studio.source=Image.new('RGB',(640,480),'white')
    studio.placement=[.3,.4,.4,.5]
    studio.place_on_side('left')
    assert studio.placement==pytest.approx([.05,.4,.4,.5])
    studio.place_on_side('right')
    assert studio.placement==pytest.approx([.55,.4,.4,.5])
    studio.creation_mode.set('Full scene')
    before=list(studio.placement)
    studio.place_on_side('left')
    assert studio.placement==before


def test_compatibility_background_selection_does_not_queue(studio, monkeypatch):
    import tkinter as tk
    from app.services.scene_advice import advise
    calls=[]
    monkeypatch.setattr(studio,'submit_after_context',lambda:calls.append('queued'))
    studio.show_scene_advice(advise('an elephant','a classroom with desks and chairs'))
    dialog=next(c for c in studio.winfo_children() if isinstance(c,tk.Toplevel))
    def walk(widget):
        for child in widget.winfo_children():
            yield child
            yield from walk(child)
    target=next(w for w in walk(dialog) if isinstance(w,tk.Button) and w.cget('text').startswith('Use background:'))
    target.invoke()
    assert studio.creation_mode.get()=='Full scene'
    assert 'elephant' in studio.prompt.get('1.0','end')
    assert 'savanna' in studio.prompt.get('1.0','end')
    assert calls==[] and not studio.busy


def test_automatic_caption_is_reused_only_for_same_photo(studio, monkeypatch):
    import json
    import desktop.studio3 as module
    calls=[];advice=[]
    studio.source=Image.new('RGB',(64,64),'white')
    studio.project='.'
    def run(*args,**kwargs):
        calls.append(1)
        return SimpleNamespace(returncode=0,stdout=json.dumps({'scene_description':'a classroom with desks','provenance':'local caption','status':'caution','explanation':'check','backgrounds':[]}))
    monkeypatch.setattr(module.subprocess,'run',run)
    monkeypatch.setattr(studio,'show_scene_advice',lambda value:advice.append(value))
    GalleryStudio.check_scene_context(studio)
    pump(studio,lambda:not studio.busy)
    GalleryStudio.check_scene_context(studio)
    assert len(calls)==1 and len(advice)==2
    studio.source=Image.new('RGB',(64,64),'blue')
    GalleryStudio.check_scene_context(studio)
    pump(studio,lambda:not studio.busy)
    assert len(calls)==2
