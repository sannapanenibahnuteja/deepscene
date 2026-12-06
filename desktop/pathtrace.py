"""Local Blender Cycles bridge. No shell, cloud service or model download."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

from PIL import Image, ImageChops, ImageDraw, ImageFilter


class RenderCancelled(RuntimeError):
    pass


def find_blender(project=None):
    candidates = []
    if project:
        candidates.extend(sorted((Path(project)/"tools").glob("blender-*/blender.exe"), reverse=True))
    found = shutil.which("blender")
    if found:
        candidates.append(Path(found))
    candidates.extend(sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender */blender.exe"), reverse=True))
    return next((path for path in candidates if path.is_file()), None)


def validate_glb(path):
    """Accept self-contained GLB 2.0 only; never import scripts or external paths."""
    path = Path(path)
    if path.suffix.lower() != ".glb" or not path.is_file():
        raise ValueError("Choose a self-contained .glb 3D model.")
    size = path.stat().st_size
    if not 20 <= size <= 256*1024*1024:
        raise ValueError("GLB files must be smaller than 256 MB.")
    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
        if magic != b"glTF" or version != 2 or length != size:
            raise ValueError("This is not a valid GLB 2.0 file.")
        chunk_length, chunk_type = struct.unpack("<I4s", stream.read(8))
        if chunk_type != b"JSON" or not 2 <= chunk_length <= min(size-20, 16*1024*1024):
            raise ValueError("The GLB JSON header is invalid or too large.")
        document = json.loads(stream.read(chunk_length))
    if not isinstance(document, dict) or document.get("asset", {}).get("version") != "2.0":
        raise ValueError("GLB asset version 2.0 is required.")
    buffers, images = document.get("buffers", []), document.get("images", [])
    if not isinstance(buffers, list) or not isinstance(images, list):
        raise ValueError("Invalid GLB buffer or image description.")
    for item in buffers + images:
        if not isinstance(item, dict):
            raise ValueError("Invalid GLB buffer or image description.")
        if "uri" in item:
            raise ValueError("Embed all textures and buffers inside the GLB before importing. External resources are not loaded.")
    return path


def composite_render(source, rgba, placement):
    """Composite actual Cycles RGBA, preserving the photo outside the edit box."""
    if rgba.size != source.size:
        rgba = rgba.resize(source.size, Image.Resampling.LANCZOS)
    rgba = rgba.convert("RGBA")
    x, y, w, h = placement
    width, height = source.size
    box = (int(x*width), int(y*height), min(width, int((x+w)*width+.999)), min(height, int((y+h)*height+.999)))
    hard = Image.new("L", source.size, 0)
    ImageDraw.Draw(hard).rectangle((box[0], box[1], box[2]-1, box[3]-1), fill=255)
    radius = max(1, min(box[2]-box[0], box[3]-box[1])*.025)
    inner = Image.new("L", source.size, 0)
    margin = max(1, round(radius*2))
    if box[2]-box[0] <= margin*2 or box[3]-box[1] <= margin*2:
        raise ValueError("Choose a larger placement box for the 3D object.")
    ImageDraw.Draw(inner).rectangle((box[0]+margin, box[1]+margin, box[2]-margin, box[3]-margin), fill=255)
    support = ImageChops.multiply(inner.filter(ImageFilter.GaussianBlur(radius)), hard)
    alpha = ImageChops.multiply(rgba.getchannel("A"), support)
    return Image.composite(rgba.convert("RGB"), source.convert("RGB"), alpha)


def render_object(source, model, placement, settings, blender, cancel, progress):
    """Run an isolated Blender process and return a PNG plus an honest receipt."""
    model = validate_glb(model)
    if not Path(blender).is_file():
        raise ValueError("Blender was not found. Locate blender.exe in the 3D panel.")
    script = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))/"cycles_scene.py"
    if not script.is_file():
        raise RuntimeError("The bundled Cycles scene script is missing; rebuild the application.")
    # Match a neutral surface tint from the support strip; this is an estimate.
    x, y, w, h = placement
    crop = source.crop((int(x*source.width), int((y+h*.8)*source.height),
                        max(int((x+w)*source.width), int(x*source.width)+1),
                        max(int((y+h*.98)*source.height), int((y+h*.8)*source.height)+1)))
    tint = [channel/255 for channel in crop.resize((1, 1)).getpixel((0, 0))]
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="deepscene-cycles-") as temp:
        folder = Path(temp)
        config = {**settings, "model": str(model.resolve()), "placement": list(placement),
                  "size": list(source.size), "surface_color": tint,
                  "output": str(folder/"render.png"), "metadata": str(folder/"metadata.json")}
        config_path = folder/"config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        logfile = folder/"blender.log"
        progress("Preparing 3D geometry", 5)
        with logfile.open("w", encoding="utf-8") as log:
            process = subprocess.Popen([str(blender), "--background", "--factory-startup", "--disable-autoexec",
                                        "--python-exit-code", "2", "--python", str(script), "--", str(config_path)],
                                       stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while process.poll() is None:
                    if cancel.wait(.3):
                        raise RenderCancelled("3D render cancelled. Your original scene is unchanged.")
                    if time.monotonic()-started > 1200:
                        raise RuntimeError("The 3D render exceeded 20 minutes. Try fewer samples or a simpler model.")
                    content = logfile.read_text(encoding="utf-8", errors="replace")[-5000:]
                    if "Rendering" in content or "Sample" in content:
                        progress("Path tracing rays and light bounces", 55)
                    elif "DEEPSCENE_GEOMETRY_READY" in content:
                        progress("Preparing the Cycles renderer", 20)
                if cancel.is_set():
                    raise RenderCancelled("3D render cancelled.")
                if process.returncode:
                    detail = logfile.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError("Blender could not render this model. " + detail)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
        progress("Compositing rendered object and shadows", 90)
        with Image.open(folder/"render.png") as rendered:
            output = composite_render(source, rendered, placement)
        metadata = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
        metadata.update({"mode": "path_traced_3d", "model_file": model.name,
                         "placement": dict(zip(("x", "y", "width", "height"), placement)),
                         "timings_seconds": {"total": round(time.monotonic()-started, 2)},
                         "limitations": "Photo is a 2D backdrop. Camera and lights are estimates/manual settings; existing photo geometry is not reconstructed. Shadows are limited to placement."})
        buffer = io.BytesIO()
        output.save(buffer, "PNG")
        progress("Render complete", 100)
        return buffer.getvalue(), {"result_metadata": metadata, "params": settings}
