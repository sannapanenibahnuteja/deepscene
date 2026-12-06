"""DeepScene native, local-only studio. No web content or cloud endpoints."""
from __future__ import annotations

import io
import ctypes
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageOps, ImageTk

BASE = "http://127.0.0.1:8000"
BG, PANEL, INK, MUTED, ACCENT = "#f5f2ea", "#e9e5db", "#222a25", "#646d63", "#d3e989"
PROFILES = {
    "Fast preview · 512 px": {"quality": "draft", "steps": 20, "sampler": "dpmpp_2m"},
    "Balanced · 768 px": {"quality": "balanced", "steps": 30, "sampler": "checkpoint"},
    "Fine detail · 1024 px": {"quality": "detail", "steps": 28, "sampler": "dpmpp_2m"},
}


class APIError(RuntimeError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class API:
    def __init__(self):
        self.token = None
        # Ignore machine proxy settings: images may only go to loopback.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, path, data=None, method=None, content_type="application/json"):
        headers = {"Content-Type": content_type}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=30) as response:
                raw = response.read()
                return json.loads(raw) if "json" in response.headers.get("Content-Type", "") else raw
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail", str(exc.code))
                if isinstance(detail, list):
                    detail = "; ".join(item.get("msg", "Invalid input") for item in detail)
            except (ValueError, AttributeError):
                detail = f"HTTP {exc.code}"
            raise APIError(str(detail), exc.code) from None
        except (urllib.error.URLError, TimeoutError):
            raise RuntimeError("Cannot reach the local backend. Click Start backend and wait for Ready.") from None

    def upload(self, png):
        boundary = secrets.token_hex(24)
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="scene.png"\r\nContent-Type: image/png\r\n\r\n').encode() + png + f'\r\n--{boundary}--\r\n'.encode()
        return self.call("/image/upload", body, content_type=f"multipart/form-data; boundary={boundary}")


def find_project():
    here = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    for folder in (here, here.parent, Path.home() / "deepscene"):
        if (folder / "docker-compose.offline.yml").is_file():
            return folder
    return None


def docker_path():
    found = shutil.which("docker")
    for candidate in (found, str(Path(os.getenv("LOCALAPPDATA", "")) / "Programs/DockerDesktop/resources/bin/docker.exe"), r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"):
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("Docker Desktop is required. Install it during setup, then reopen DeepScene.")


def run_command(command, cwd=None, timeout=180):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if result.returncode:
        # Do not display full compose output, which can include expanded secrets.
        raise RuntimeError("Backend startup failed. Open Docker Desktop and check that the engine is running and the local images are installed. See docs/DESKTOP.md.")
    return result.stdout


class Studio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DeepScene Studio 2 — Local AI")
        self.tk.call("tk", "scaling", 1.1)
        width, height = min(1180, self.winfo_screenwidth()-60), min(880, self.winfo_screenheight()-70)
        self.geometry(f"{width}x{height}+{max(0,(self.winfo_screenwidth()-width)//2)}+20")
        self.minsize(min(940, width), min(760, height))
        self.configure(bg=BG)
        self.api = API()
        self.events = queue.Queue()
        self.project = find_project()
        self.source = self.result = self.result_bytes = None
        self.receipt = None
        self.job = None
        self.busy = self.ready = self.connected = False
        self.starting = False
        self.resume_pending = False
        self.placement = [.3, .4, .4, .5]
        self.display_rect = None
        self.drag_start = None
        self.show_original = False
        self.started = 0
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.make_ui()
        self.after(80, self.drain)

    def label(self, parent, text, size=11, color=INK, **kwargs):
        return tk.Label(parent, text=text, font=("Segoe UI", size), bg=parent.cget("bg"), fg=color, **kwargs)

    def button(self, parent, text, command, primary=False):
        base = ACCENT if primary else PANEL
        b = tk.Button(parent, text=text, command=command, bg=base, fg=INK,
                      activebackground="#bed274", activeforeground=INK, relief="flat", bd=0,
                      font=("Segoe UI", 11), padx=18, pady=9, cursor="hand2", takefocus=True)
        b.bind("<Enter>", lambda e: b.configure(bg="#c7dd7c" if primary else "#ddd8cb"))
        b.bind("<Leave>", lambda e: b.configure(bg=base))
        return b

    def make_ui(self):
        top = tk.Frame(self, bg=BG, padx=28, pady=18)
        top.pack(fill="x")
        self.label(top, "◈  DEEPSCENE", 15).pack(side="left")
        self.label(top, "LOCAL INFERENCE  /  NO CLOUD", 10, MUTED).pack(side="left", padx=25)
        self.signin = self.button(top, "Local account", self.auth_dialog)
        self.signin.pack(side="right")
        self.start = self.button(top, "Start backend", self.start_backend, True)
        self.start.pack(side="right", padx=12)
        heading = tk.Frame(self, bg=BG, padx=28)
        heading.pack(fill="x")
        tk.Label(heading, text="A little imagination.\nA whole new scene.", font=("Georgia", 26), bg=BG, fg=INK, justify="left").pack(side="left")
        self.label(heading, "Add an object. Keep the atmosphere.\nYour images and models stay on this computer.", 11, MUTED, justify="right").pack(side="right")
        body = tk.Frame(self, bg=BG, padx=28, pady=22)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=PANEL)
        left.pack(side="left", fill="both", expand=True)
        toolbar = tk.Frame(left, bg=PANEL, padx=12, pady=6)
        toolbar.pack(fill="x")
        self.upload_button = self.button(toolbar, "+ Open scene", self.open_image)
        self.upload_button.pack(side="left")
        self.button(toolbar, "Reset placement", self.reset_placement).pack(side="left", padx=4)
        self.compare = self.button(toolbar, "Compare original", self.toggle)
        self.compare.pack(side="right")
        self.canvas = tk.Canvas(left, bg="#e5e1d7", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.render())
        self.canvas.bind("<ButtonPress-1>", self.begin_box)
        self.canvas.bind("<B1-Motion>", self.move_box)
        self.canvas.bind("<ButtonRelease-1>", self.end_box)
        self.label(left, "Drag on the original to choose where the object should appear.", 10, MUTED).pack(pady=12)
        right = tk.Frame(body, bg=BG, width=290, padx=22)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.label(right, "01 / DESCRIBE YOUR OBJECT", 10, MUTED).pack(anchor="w", pady=(8, 12))
        self.prompt = tk.Text(right, height=5, wrap="word", font=("Segoe UI", 12), bg="white", fg=INK, relief="flat", padx=12, pady=12)
        self.prompt.pack(fill="x")
        self.prompt.insert("1.0", "A red ceramic coffee mug standing upright on the wooden table, photorealistic")
        self.label(right, "02 / GENERATION", 10, MUTED).pack(anchor="w", pady=(22, 10))
        self.label(right, "Quality / speed", 10).pack(anchor="w")
        self.profile = ttk.Combobox(right, values=list(PROFILES), state="readonly", width=10)
        self.profile.set("Fine detail · 1024 px")
        self.profile.pack(fill="x", pady=5)
        self.label(right, "Seed (blank = new variation)", 10).pack(anchor="w", pady=(10, 2))
        self.seed = tk.Entry(right, font=("Segoe UI", 11), relief="flat")
        self.seed.pack(fill="x", ipady=6)
        self.box_text = self.label(right, "Placement: 30%, 40% · 40% × 50%", 9, MUTED, wraplength=250, justify="left")
        self.box_text.pack(anchor="w", pady=14)
        self.generate = self.button(right, "Generate scene  →", self.submit, True)
        self.generate.pack(fill="x", pady=4)
        self.cancel_button = self.button(right, "Cancel current job", self.cancel)
        self.cancel_button.pack(fill="x", pady=4)
        self.save = self.button(right, "Save image ↓", self.save_image)
        self.save.pack(fill="x", pady=4)
        self.label(right, "Enclose the entire object, with its base on a surface. One object or connected arrangement works best. Inspect every result.", 10, MUTED, wraplength=245, justify="left").pack(anchor="w", pady=16)
        footer = tk.Frame(self, bg=BG, padx=28, pady=10)
        footer.pack(fill="x")
        self.status = self.label(footer, "Start the backend, then sign in to your local account.", 10, MUTED)
        self.status.pack(anchor="w")
        self.progress = ttk.Progressbar(footer, maximum=100)
        self.progress.pack(fill="x", pady=8)
        self.update_buttons()

    def background(self, fn, done):
        def work():
            try:
                self.events.put((done, fn(), None))
            except Exception as exc:
                self.events.put((done, None, exc))
        threading.Thread(target=work, daemon=True).start()

    def drain(self):
        while not self.events.empty():
            callback, value, error = self.events.get()
            callback(value, error)
        self.after(80, self.drain)

    def update_buttons(self):
        self.start.config(state="disabled" if self.busy or self.starting else "normal")
        self.generate.config(state="normal" if self.ready and self.connected and self.source and not self.busy else "disabled")
        self.upload_button.config(state="disabled" if self.busy else "normal")
        self.cancel_button.config(state="normal" if self.busy and self.job else "disabled")
        self.save.config(state="normal" if self.result_bytes else "disabled")
        self.signin.config(state="normal" if self.ready and not self.busy else "disabled")

    def start_backend(self):
        if not self.project:
            chosen = filedialog.askdirectory(title="Select the DeepScene project folder")
            if not chosen:
                return
            self.project = Path(chosen)
        if not (self.project / ".env").is_file() or not (self.project / "docker-compose.offline.yml").is_file():
            messagebox.showerror("Setup needed", "Select the configured DeepScene project folder containing .env and docker-compose.offline.yml.")
            return
        self.starting = True
        self.update_buttons()
        self.status.config(text="Starting local services on an internet-isolated network…")
        self.progress.start(15)
        project = self.project
        def start():
            docker = docker_path()
            run_command([docker, "info", "--format", "{{.ServerVersion}}"], timeout=20)
            recreate = []
            try:
                containers = json.loads(run_command([docker, "inspect", *[f"deepscene-{name}-1" for name in ("api", "worker", "postgres", "redis", "beat", "dispatcher")]]))
                if not all("deepscene_offline" in item["NetworkSettings"]["Networks"] for item in containers):
                    recreate = ["--force-recreate"]
            except (RuntimeError, ValueError, KeyError):
                recreate = ["--force-recreate"]
            # Never pull or build here: opening the application cannot download models/images.
            run_command([docker, "compose", "-f", "docker-compose.yml", "-f", "docker-compose.gpu.yml", "-f", "docker-compose.offline.yml", "up", "-d", "--no-build", "--pull", "never", *recreate], project)
            for _ in range(45):
                try:
                    if self.api.call("/health")["status"] == "healthy":
                        # Verify the actual network rather than merely assuming offline mode.
                        network = json.loads(run_command([docker, "network", "inspect", "deepscene_offline"]))[0]
                        if not network.get("Internal"):
                            raise RuntimeError("Offline network isolation was not enabled.")
                        return True
                except RuntimeError:
                    time.sleep(2)
            raise RuntimeError("The local backend did not become healthy. Check Docker Desktop, then try again.")
        def done(value, error):
            self.starting = False
            self.progress.stop()
            self.progress["value"] = 0
            self.start.config(state="normal", text="Backend ready" if value else "Start backend")
            self.ready = bool(value)
            self.status.config(text=error or "Ready · internet-isolated backend. Sign in to begin.")
            self.update_buttons()
        self.background(start, done)

    def auth_dialog(self):
        dialog = tk.Toplevel(self)
        dialog.title("Local account — stored only in DeepScene")
        dialog.configure(bg=BG)
        dialog.geometry("390x310")
        dialog.transient(self)
        dialog.grab_set()
        self.label(dialog, "Your local studio account", 17).pack(pady=16)
        self.label(dialog, "Email (no verification email is sent)", 10).pack()
        email = tk.Entry(dialog, width=36, font=("Segoe UI", 11))
        email.pack(pady=5)
        self.label(dialog, "Password · at least 12 characters to register", 10).pack()
        password = tk.Entry(dialog, show="●", width=36, font=("Segoe UI", 11))
        password.pack(pady=5)
        notice = self.label(dialog, "Credentials never leave the local backend.", 9, MUTED, wraplength=350)
        notice.pack(pady=10)
        buttons = tk.Frame(dialog, bg=BG)
        buttons.pack()
        def authenticate(register=False):
            address, secret = email.get().strip(), password.get()
            for b in buttons.winfo_children():
                b.config(state="disabled")
            def work():
                if register:
                    self.api.call("/auth/register", {"email": address, "password": secret})
                return self.api.call("/auth/login", urllib.parse.urlencode({"username": address, "password": secret}).encode(), content_type="application/x-www-form-urlencoded")
            def done(value, error):
                if not dialog.winfo_exists():
                    return
                for b in buttons.winfo_children():
                    b.config(state="normal")
                if error:
                    notice.config(text=error)
                    return
                self.api.token = value["access_token"]
                self.connected = True
                self.signin.config(text="Account connected")
                self.status.config(text="Ready. Open a scene, select placement, and describe an object.")
                dialog.destroy()
                if self.resume_pending and self.job:
                    self.resume_pending = False
                    self.busy = True
                    self.poll()
                self.update_buttons()
            self.background(work, done)
        self.button(buttons, "Sign in", authenticate, True).pack(side="left", padx=5)
        self.button(buttons, "Create account", lambda: authenticate(True)).pack(side="left", padx=5)
        email.focus_set()

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")])
        if not path:
            return
        self.load_image(path)

    def load_image(self, path):
        try:
            with Image.open(path) as img:
                if img.width * img.height > 16_000_000 or max(img.size) > 4096:
                    raise ValueError("Choose an image up to 4096 pixels per side and 16 megapixels.")
                oriented = ImageOps.exif_transpose(img).convert("RGBA")
                self.source = Image.new("RGB", oriented.size, "white")
                self.source.paste(oriented, mask=oriented.getchannel("A"))
            self.result = self.result_bytes = None
            self.show_original = True
            self.reset_placement()
            self.render()
            self.update_buttons()
        except Exception as exc:
            messagebox.showerror("Cannot open image", str(exc))

    def render(self):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        active = self.source if self.show_original or self.result is None else self.result
        if active is None or min(w, h) < 5:
            self.canvas.create_text(w / 2, h / 2, text="Your scene starts here\n\nOpen a photograph to begin", fill=MUTED, font=("Georgia", 20), justify="center")
            return
        preview = active.copy()
        preview.thumbnail((max(1, w - 24), max(1, h - 24)), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(preview)
        x, y = (w-preview.width)/2, (h-preview.height)/2
        self.display_rect = (x, y, preview.width, preview.height)
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        if self.show_original or self.result is None:
            px, py, pw, ph = self.placement
            self.canvas.create_rectangle(x+px*preview.width, y+py*preview.height, x+(px+pw)*preview.width, y+(py+ph)*preview.height, outline="#bed873", width=2, dash=(6, 4))
        self.compare.config(text="Show result" if self.show_original and self.result else "Compare original")

    def coordinate(self, event):
        x, y, w, h = self.display_rect
        return max(0, min(1, (event.x-x)/w)), max(0, min(1, (event.y-y)/h))

    def begin_box(self, event):
        if self.source is not None and not self.busy and (self.show_original or self.result is None):
            self.drag_start = self.coordinate(event)

    def move_box(self, event):
        if self.drag_start:
            a, b = self.drag_start
            c, d = self.coordinate(event)
            width, height = abs(c-a), abs(d-b)
            if width >= .02 and height >= .02 and width*height <= .85:
                self.placement = [min(a,c), min(b,d), width, height]
                self.box_text.config(text="Placement: %.0f%%, %.0f%% · %.0f%% × %.0f%%" % tuple(n*100 for n in self.placement))
                self.render()

    def end_box(self, event):
        self.move_box(event)
        self.drag_start = None

    def toggle(self):
        if self.result:
            self.show_original = not self.show_original
            self.render()

    def reset_placement(self):
        if self.busy:
            return
        self.placement = [.3, .4, .4, .5]
        self.box_text.config(text="Placement: 30%, 40% · 40% × 50%")
        self.show_original = True
        self.render()

    def submit(self):
        prompt = self.prompt.get("1.0", "end").strip()
        if not 1 <= len(prompt) <= 2000:
            messagebox.showerror("Prompt needed", "Describe the object in 1–2000 characters.")
            return
        try:
            seed = int(self.seed.get()) if self.seed.get().strip() else None
            if seed is not None and not 0 <= seed <= 2**32-1:
                raise ValueError()
        except ValueError:
            messagebox.showerror("Invalid seed", "Use a whole number from 0 to 4294967295, or leave blank.")
            return
        self.prepare_submission()
        payload = {"prompt": prompt, **PROFILES[self.profile.get()], "seed": seed, **self.generation_options(),
                   "placement": dict(zip(("x", "y", "width", "height"), self.placement))}
        buffer = io.BytesIO()
        self.source.save(buffer, format="PNG")
        png = buffer.getvalue()
        self.busy, self.job = True, None
        # Never leave an old success visible while a new/failed job is running.
        self.result = self.result_bytes = None
        self.receipt = None
        self.show_original = True
        self.render()
        self.started = time.monotonic()
        self.status.config(text="Uploading to your local backend…")
        self.progress["value"] = 0
        self.update_buttons()
        def work():
            uploaded = self.api.upload(png)
            self.api.call("/image/generate", {"job_id": uploaded["job_id"], **payload})
            return uploaded["job_id"]
        def done(value, error):
            if error:
                self.finish(error)
                return
            self.job = value
            self.update_buttons()
            self.poll()
        self.background(work, done)

    def prepare_submission(self):
        """Frontends may create a new canvas after prompt/seed validation."""

    def generation_options(self):
        return {}

    def poll(self):
        if not self.busy or not self.job:
            return
        job = self.job
        def done(value, error):
            if not self.busy or self.job != job:
                return
            if error:
                if isinstance(error, APIError) and error.status == 401:
                    self.connected = False
                    self.resume_pending = True
                    self.finish("Session expired. Sign in again; the job will be resumed.")
                    return
                self.status.config(text="Connection interrupted; retrying status in 5 seconds. Job may still be running.")
                self.after(5000, self.poll)
                return
            self.progress["value"] = value["progress"]
            self.status.config(text=f'{value["stage"].replace("_", " ").title()} · {value["progress"]}% · {int(time.monotonic()-self.started)} seconds')
            if value["status"] == "completed":
                def download():
                    return self.api.call(f"/jobs/{job}/result"), self.api.call(f"/jobs/{job}")
                self.background(download, lambda data, err: self.got_result(data, err) if self.busy and self.job == job else None)
            elif value["status"] in ("failed", "cancelled"):
                self.finish(value.get("error") or value["status"].title())
            else:
                self.after(2500, self.poll)
        self.background(lambda: self.api.call(f"/jobs/{job}/status"), done)

    def got_result(self, data, error):
        if error:
            self.finish(error)
            return
        self.result_bytes, self.receipt = data
        self.result = Image.open(io.BytesIO(self.result_bytes)).convert("RGB")
        self.show_original = False
        self.render()
        self.finish(f"Complete · {int(time.monotonic()-self.started)} seconds. Inspect the result before saving.")

    def finish(self, text):
        self.busy = False
        self.status.config(text=text)
        self.update_buttons()

    def cancel(self):
        if not self.job or not messagebox.askyesno("Cancel generation?", "Cancel and remove this unfinished job? Your original file is not affected. The worker may need a moment to stop."):
            return
        job = self.job
        def done(value, error):
            if error:
                self.status.config(text=error)
            else:
                self.job = None
                self.finish("Cancelled. You can try another object.")
        self.background(lambda: self.api.call(f"/jobs/{job}", method="DELETE"), done)

    def save_image(self):
        if not self.result_bytes:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="deepscene-result.png", filetypes=[("PNG image", "*.png")])
        if path:
            try:
                Path(path).write_bytes(self.result_bytes)
                if self.receipt:
                    Path(path + ".json").write_text(json.dumps(self.receipt, indent=2), encoding="utf-8")
                self.status.config(text=f"Saved: {path}")
            except OSError as exc:
                messagebox.showerror("Cannot save", str(exc))

    def close(self):
        if self.busy and not messagebox.askyesno("Generation is running", "Closing the window does not cancel generation. Close anyway? Use Cancel first if you want to stop the job."):
            return
        self.destroy()


if __name__ == "__main__":
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    Studio().mainloop()
