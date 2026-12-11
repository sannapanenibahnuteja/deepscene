"""Exercise the actual frozen GUI without submitting jobs or using the network."""
import sys
import tkinter as tk

from PIL import Image

import app
from app.services.scene_advice import advise
from desktop import app as client


def verify(studio):
    assert hasattr(app, "__path__"), "Backend app resolved to a plain module"
    assert client.__name__ == "desktop.app"
    assert studio.profile.get() in client.PROFILES
    studio.update()
    assert studio.generate.winfo_exists()
    studio.source = Image.new("RGB", (640, 480), "white")
    studio.place_on_side("left")
    assert abs(studio.placement[0] - .05) < .001
    studio.place_on_side("right")
    assert abs(studio.placement[0] - .55) < .001
    result = advise("an elephant", "a classroom with desks and chairs")
    assert result["status"] == "caution" and result["backgrounds"]
    studio.show_scene_advice(result)
    dialog = next(w for w in studio.winfo_children() if isinstance(w, tk.Toplevel))
    studio.update()
    dialog.destroy()
    studio.creation_mode.set("Full scene")
    studio.change_creation_mode()
    assert studio.generation_options()["mode"] == "full_scene"
    assert studio.job is None and not studio.busy
    return {
        "passed": True,
        "frozen": bool(getattr(sys, "frozen", False)),
        "title": studio.title(),
        "backend_package": app.__name__,
        "frontend_module": client.__name__,
        "checks": ["package imports", "Tk window and controls", "quality preset",
                   "left/right placement", "compatibility dialog", "full-scene controls", "no job queued"],
    }
