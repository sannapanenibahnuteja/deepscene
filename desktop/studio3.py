"""Warm gallery frontend; inherits the local API, auth and job lifecycle."""
from __future__ import annotations

import ctypes
import base64
import io
import json
import hashlib
import subprocess
from tkinter import simpledialog
import os
import sys
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

# Support direct source execution, while the EXE uses launch_studio.py at
# the project root. Never import desktop/app.py under the bare name "app".
if not getattr(sys, "frozen", False) and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.scene_advice import advise
from desktop import app as base
from desktop import pathtrace

BG, PAPER, PANEL = "#f6f1e8", "#fffcf7", "#eae3d8"
INK, MUTED, CORAL = "#302d2a", "#756d64", "#ad4937"
LINE, GREEN = "#d9cfc1", "#4f6756"
base.BG, base.PANEL, base.INK, base.MUTED, base.ACCENT = BG, PANEL, INK, MUTED, CORAL

EXAMPLES = {
    "Coffee break": "A small matte terracotta coffee mug resting on the surface, soft natural highlights, photorealistic",
    "Still life": "A single ripe pear resting on the surface, subtle natural skin texture, photorealistic",
    "Little garden": "A small succulent in a handmade ceramic pot resting on the surface, photorealistic",
    "Panel guest": "A small yellow rubber duck wearing a tiny black bow tie, resting on the surface, photographed in natural light",
}
SCENE_EXAMPLES = {
    "Coffee break": "A sunlit modern cafe interior, oak tables, comfortable chairs, tall windows on the left, indoor plants, natural materials, architectural photograph, no people",
    "Still life": "A warm minimalist kitchen with sage cabinets, a pale stone island, a large window on the left, soft daylight, architectural interior photograph, no people",
    "Little garden": "A peaceful glass greenhouse filled with leafy plants, a stone path and a small wooden bench, soft morning sunlight, realistic photograph, no people",
    "Panel guest": "A cozy meeting room with a wooden conference table, comfortable chairs and one small yellow rubber duck as the guest of honour, soft window light, realistic photograph",
}
SCENE_SIZES = {"Landscape · 4:3": (1024, 768), "Square · 1:1": (1024, 1024), "Portrait · 3:4": (768, 1024)}


def moved_box(box, dx, dy):
    x, y, w, h = box
    return [max(0, min(1-w, x+dx)), max(0, min(1-h, y+dy)), w, h]


def resized_box(anchor, point):
    a, b = anchor
    c, d = point
    w, h = abs(c-a), abs(d-b)
    if w < .02 or h < .02 or w*h > .85:
        return None
    return [min(a, c), min(b, d), w, h]


class GalleryButton(tk.Button):
    """A keyboard-accessible native button with a short, cancellable hover fade."""
    def __init__(self, parent, text, command, primary=False, **kwargs):
        self.base_color = CORAL if primary else PANEL
        self.hover_color = "#8e382b" if primary else "#ddd2c3"
        self.animation = None
        super().__init__(parent, text=text, command=command, bg=self.base_color,
                         fg=PAPER if primary else INK, disabledforeground="#a3978a",
                         activebackground=self.hover_color, activeforeground=PAPER if primary else INK,
                         relief="flat", bd=0, font=("Segoe UI", 10), padx=13, pady=9,
                         cursor="hand2", takefocus=True, highlightthickness=1,
                         highlightbackground=self.base_color, highlightcolor=CORAL, **kwargs)
        self.bind("<Enter>", lambda e: self.fade(self.hover_color))
        self.bind("<Leave>", lambda e: self.fade(self.base_color))
        self.bind("<Return>", lambda e: self.invoke())
        self.bind("<Destroy>", self.stop_animation)

    def stop_animation(self, event=None):
        if self.animation:
            self.after_cancel(self.animation)
            self.animation = None

    def fade(self, target):
        self.stop_animation()
        if self.cget("state") == "disabled":
            return
        reduced = getattr(self.winfo_toplevel(), "reduced_motion", None)
        if reduced and reduced.get():
            self.config(bg=target)
            return
        start = self.winfo_rgb(self.cget("bg"))
        end = self.winfo_rgb(target)
        def frame(n=1):
            color = "#" + "".join(f"{round((a+(b-a)*n/5)/257):02x}" for a, b in zip(start, end))
            self.config(bg=color)
            self.animation = self.after(24, lambda: frame(n+1)) if n < 5 else None
        frame()


class GalleryStudio(base.Studio):
    def __init__(self):
        self.zoom = 1.0
        self.view_mode = "original"
        self.split = .5
        self.history = []
        self.active_history = None
        self._caption_cache = {}
        self._thumb_key = None
        self._render_timer = None
        self._gesture = None
        self._phase = 0
        self._rendering = False
        self.render_cancel = threading.Event()
        self.model_path = None
        self.blender_path = None
        self._last_creation_mode = "Add object"
        self._prompt_drafts = {"Add object": EXAMPLES["Coffee break"], "Full scene": SCENE_EXAMPLES["Still life"]}
        super().__init__()
        self.title("DeepScene — Gallery Studio 3.2.1")
        width, height = min(1580, self.winfo_screenwidth()-70), min(1050, self.winfo_screenheight()-80)
        self.geometry(f"{width}x{height}+{max(0,(self.winfo_screenwidth()-width)//2)}+20")
        self.minsize(min(1020, width), min(700, height))
        self.bind("<Control-o>", lambda e: self.open_image() if not self.busy else None)
        self.bind("<Control-s>", lambda e: self.save_image())
        self.bind("<Control-Return>", self.generate_shortcut)
        self.after(100, self.animate)

    def button(self, parent, text, command, primary=False):
        return GalleryButton(parent, text, command, primary)

    def make_ui(self):
        self.tk.call("tk", "scaling", 1.35)
        self.reduced_motion = tk.BooleanVar(value=False)
        self.creation_mode = tk.StringVar(value="Add object")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox", padding=7, fieldbackground=PAPER, background=PANEL, foreground=INK)
        style.configure("Horizontal.TProgressbar", troughcolor=PANEL, background=CORAL, borderwidth=0)
        style.configure("Horizontal.TScale", background=BG, troughcolor=LINE)
        style.configure("Gallery.TNotebook", background=BG, borderwidth=0)
        style.configure("Gallery.TNotebook.Tab", background=PANEL, padding=(14, 9), font=("Segoe UI", 10))
        style.map("Gallery.TNotebook.Tab", background=[("selected", PAPER)], foreground=[("selected", CORAL)])
        top = tk.Frame(self, bg=BG, padx=26, pady=18)
        top.pack(fill="x")
        self.label(top, "â—ˆ", 27, CORAL).pack(side="left", padx=(0, 10))
        brand = tk.Frame(top, bg=BG)
        brand.pack(side="left")
        self.label(brand, "D E E P S C E N E", 13).pack(anchor="w")
        self.label(brand, "G A L L E R Y   S T U D I O   /   0 3", 8, MUTED).pack(anchor="w", pady=(3, 0))
        self.signin = self.button(top, "Local account", self.auth_dialog)
        self.signin.pack(side="right")
        self.start = self.button(top, "Start backend", self.start_backend)
        self.start.pack(side="right", padx=8)
        self.label(top, "ON YOUR COMPUTER", 8, GREEN).pack(side="right", padx=14)
        hero = tk.Frame(self, bg=BG, padx=28)
        hero.pack(fill="x", pady=(0, 16))
        tk.Label(hero, text="Make room for imagination.", font=("Georgia", 28), bg=BG, fg=INK).pack(side="left")
        self.label(hero, "A photograph. A possibility. Your point of view.", 10, MUTED).pack(side="right", pady=(12, 0))

        footer = tk.Frame(self, bg=BG, padx=28, pady=8)
        footer.pack(side="bottom", fill="x")
        self.status = self.label(footer, "Start the backend, then sign in to your local account.", 10, MUTED, anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        tk.Checkbutton(footer, text="Reduce motion", variable=self.reduced_motion, bg=BG, fg=MUTED,
                       activebackground=BG, font=("Segoe UI", 9), relief="flat").pack(side="right")
        self.progress = ttk.Progressbar(self, maximum=100)
        self.progress.pack(side="bottom", fill="x", padx=28, pady=(3, 0))

        gallery = tk.Frame(self, bg=BG, padx=28, pady=8)
        gallery.pack(side="bottom", fill="x")
        caption = tk.Frame(gallery, bg=BG)
        caption.pack(side="left", padx=(0, 18))
        self.label(caption, "YOUR EXPLORATIONS", 8, CORAL).pack(anchor="w")
        self.label(caption, "This session", 12).pack(anchor="w", pady=4)
        self.history_strip = tk.Frame(gallery, bg=BG, height=66)
        self.history_strip.pack(side="left", fill="x", expand=True)
        self.draw_history()

        body = tk.Frame(self, bg=BG, padx=28)
        body.pack(fill="both", expand=True)
        right = tk.Frame(body, bg=BG, width=370)
        right.pack(side="right", fill="y", padx=(20, 0))
        right.pack_propagate(False)
        left = tk.Frame(body, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="both", expand=True)
        toolbar = tk.Frame(left, bg=PAPER, padx=10, pady=8)
        toolbar.pack(fill="x")
        self.upload_button = self.button(toolbar, "+ Open scene", self.open_image)
        self.upload_button.pack(side="left")
        self.view_buttons = {}
        for mode, text in (("original", "Original"), ("result", "Result"), ("compare", "Compare")):
            b = self.button(toolbar, text, lambda m=mode: self.set_view(m))
            b.pack(side="left", padx=(6 if mode == "original" else 2, 0))
            self.view_buttons[mode] = b
        self.compare = self.view_buttons["compare"]
        self.canvas = tk.Canvas(left, bg=PANEL, highlightthickness=0, cursor="crosshair", takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.schedule_render)
        self.canvas.bind("<ButtonPress-1>", self.begin_box)
        self.canvas.bind("<B1-Motion>", self.move_box)
        self.canvas.bind("<ButtonRelease-1>", self.end_box)
        self.canvas.bind("<Motion>", self.canvas_cursor)
        self.canvas.bind("<MouseWheel>", lambda e: self.change_zoom(1.2 if e.delta > 0 else 1/1.2))
        for key, dx, dy in (("Left", -.005, 0), ("Right", .005, 0), ("Up", 0, -.005), ("Down", 0, .005)):
            self.canvas.bind(f"<{key}>", lambda e, x=dx, y=dy: self.nudge(x, y))
        controls = tk.Frame(left, bg=PAPER, padx=12, pady=5)
        controls.pack(fill="x")
        self.button(controls, "−", lambda: self.change_zoom(1/1.2)).pack(side="right")
        self.zoom_text = self.button(controls, "Fit", self.fit)
        self.zoom_text.pack(side="right", padx=2)
        self.button(controls, "+", lambda: self.change_zoom(1.2)).pack(side="right")
        self.reset_button = self.button(controls, "Reset placement", self.reset_placement)
        self.reset_button.pack(side="left")
        self.compare_value = tk.DoubleVar(value=50)
        self.wipe = ttk.Scale(controls, from_=0, to=100, variable=self.compare_value, command=self.wipe_changed)
        self.wipe.pack(side="left", fill="x", expand=True, padx=15)
        self.canvas_hint = self.label(left, "DRAW a box · DRAG inside to move · CORNERS to resize", 9, MUTED)
        self.canvas_hint.pack(pady=8)

        tabs = ttk.Notebook(right, style="Gallery.TNotebook")
        self.tabs = tabs
        tabs.bind("<<NotebookTabChanged>>", lambda e: self.render())
        tabs.pack(fill="both", expand=True)
        create = tk.Frame(tabs, bg=PAPER)
        cues = tk.Frame(tabs, bg=PAPER)
        render_tab = tk.Frame(tabs, bg=PAPER)
        tabs.add(create, text="Create")
        tabs.add(render_tab, text="3D render")
        tabs.add(cues, text="Scene cues")
        create_actions = tk.Frame(create, bg=PAPER, padx=16, pady=10)
        create_actions.pack(side="bottom", fill="x")
        # A scrolling inspector keeps Generate accessible on shorter displays.
        scroller = tk.Canvas(create, bg=PAPER, highlightthickness=0)
        scrollbar = ttk.Scrollbar(create, orient="vertical", command=scroller.yview)
        scrollbar.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        scroller.configure(yscrollcommand=scrollbar.set)
        form = tk.Frame(scroller, bg=PAPER, padx=16, pady=14)
        form_id = scroller.create_window(0, 0, anchor="nw", window=form)
        form.bind("<Configure>", lambda e: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda e: scroller.itemconfigure(form_id, width=e.width))
        self.inspector_scroll = scroller
        self.mode_picker = ttk.Combobox(form, textvariable=self.creation_mode, values=["Add object", "Full scene"], state="readonly", font=("Segoe UI", 11))
        self.mode_picker.pack(fill="x", pady=(0, 6))
        self.mode_picker.bind("<<ComboboxSelected>>", self.change_creation_mode)
        self.mode_info = self.label(form, "Add an object to your photograph.", 9, MUTED, wraplength=290, justify="left")
        self.mode_info.pack(anchor="w", pady=(0, 8))
        self.scene_aspect = ttk.Combobox(form, values=list(SCENE_SIZES), state="disabled", font=("Segoe UI", 10))
        self.scene_aspect.set("Landscape · 4:3")
        self.scene_aspect.pack(fill="x", pady=(0, 12))
        self.scene_aspect.bind("<<ComboboxSelected>>", lambda e: self.update_buttons())
        self.label(form, "01  /  THE IDEA", 9, CORAL).pack(anchor="w")
        self.label(form, "What belongs here?", 18).pack(anchor="w", pady=(7, 10))
        self.prompt = tk.Text(form, height=5, wrap="word", font=("Segoe UI", 11), bg=BG, fg=INK,
                              relief="flat", padx=12, pady=10, insertbackground=CORAL,
                              highlightthickness=1, highlightbackground=LINE, highlightcolor=CORAL, undo=True)
        self.prompt.pack(fill="x")
        self.prompt.insert("1.0", EXAMPLES["Coffee break"])
        self.label(form, "A little inspiration", 9, MUTED).pack(anchor="w", pady=(10, 4))
        chip_grid = tk.Frame(form, bg=PAPER)
        chip_grid.pack(fill="x")
        self.example_buttons = []
        for index, name in enumerate(EXAMPLES):
            b = self.button(chip_grid, name, lambda n=name: self.use_prompt(n))
            b.config(font=("Segoe UI", 9), padx=8, pady=6)
            b.grid(row=index//2, column=index%2, sticky="ew", padx=(0, 4), pady=3)
            self.example_buttons.append(b)
        chip_grid.columnconfigure((0, 1), weight=1)
        self.label(form, "02  /  THE CRAFT", 9, CORAL).pack(anchor="w", pady=(20, 8))
        self.profile = ttk.Combobox(form, values=list(base.PROFILES), state="readonly", font=("Segoe UI", 10))
        self.profile.set("Fine detail · 1024 px")
        self.profile.pack(fill="x")
        self.label(form, "Seed · leave blank to explore", 9, MUTED).pack(anchor="w", pady=(12, 5))
        row = tk.Frame(form, bg=PAPER)
        row.pack(fill="x")
        self.seed = tk.Entry(row, font=("Segoe UI", 11), relief="flat", bg=BG, fg=INK,
                             highlightthickness=1, highlightbackground=LINE, highlightcolor=CORAL)
        self.seed.config(validate="key", validatecommand=(self.register(self.validate_seed_text), "%P"))
        self.seed.pack(side="left", fill="x", expand=True, ipady=7)
        self.button(row, "New", lambda: self.seed.delete(0, "end") if not self.busy else None).pack(side="right", padx=(5, 0))
        self.box_text = self.label(form, "", 9, MUTED, justify="left", wraplength=260)
        self.box_text.pack(anchor="w", pady=(12, 6))
        self.placement_help = self.label(form, "Place the bottom of your box on a surface. Leave room around the object for its shadow.", 9, MUTED,
                   wraplength=260, justify="left")
        self.placement_help.pack(anchor="w", pady=(0, 12))
        placement_row = tk.Frame(form, bg=PAPER)
        placement_row.pack(fill="x", pady=(0, 8))
        self.side_buttons = []
        for side in ("left", "center", "right"):
            button = self.button(placement_row, side.title(), lambda s=side: self.place_on_side(s))
            button.config(padx=8, pady=5, font=("Segoe UI", 9))
            button.pack(side="left", fill="x", expand=True, padx=2)
            self.side_buttons.append(button)
        self.generation_notice = self.label(create_actions, "", 10, MUTED, wraplength=290, justify="left")
        self.generation_notice.pack(anchor="w", pady=(0, 8))
        self.generate = self.button(create_actions, "Generate scene  ↗", self.submit, True)
        self.generate.pack(fill="x", pady=(0, 6))
        actions = tk.Frame(create_actions, bg=PAPER)
        actions.pack(fill="x")
        self.cancel_button = self.button(actions, "Cancel", self.cancel)
        self.cancel_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.save = self.button(actions, "Save PNG ↓", self.save_image)
        self.save.pack(side="left", fill="x", expand=True)
        self.reuse = self.button(create_actions, "Use result as next scene", self.reuse_result)
        self.reuse.pack(fill="x", pady=(6, 0))
        self.label(form, "One object or connected arrangement works best. Inspect each result before saving.", 9, MUTED,
                   wraplength=260, justify="left").pack(anchor="w", pady=(12, 4))
        for widget in (form, *form.winfo_children()):
            if not isinstance(widget, (tk.Text, ttk.Combobox)):
                widget.bind("<MouseWheel>", lambda e: scroller.yview_scroll(-1 if e.delta > 0 else 1, "units"), add="+")

        self.context_text = tk.Text(cues, wrap="word", bg=PAPER, fg=INK, relief="flat", padx=18, pady=20,
                                    font=("Segoe UI", 11), cursor="arrow", state="disabled")
        self.context_text.pack(fill="both", expand=True)
        self.context_text.tag_configure("heading", foreground=CORAL, font=("Segoe UI", 10, "bold"), spacing1=14, spacing3=6)
        self.context_text.tag_configure("body", spacing3=12)
        self.make_render_panel(render_tab)
        self.update_context()
        self.placement_label()
        self.update_buttons()

    def schedule_render(self, event=None):
        if self._render_timer:
            self.after_cancel(self._render_timer)
        self._render_timer = self.after(35, self.render)

    def place_on_side(self, side):
        if self.busy or self.source is None or self.full_scene_controls():
            return
        _, y, width, height = self.placement
        center = {"left": .25, "center": .5, "right": .75}[side]
        self.placement = [max(0, min(1-width, center-width/2)), y, width, height]
        self.view_mode, self.show_original = "original", True
        self.placement_label()
        self.render()
        self.status.config(text=f"Placement moved to your {side}. Adjust its base to the support surface before generating.")

    def render(self):
        self._render_timer = None
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(w, h) < 5:
            return
        if self.source is None:
            self.display_rect = None
            cx, cy = w/2, h/2-38
            r = min(w*.19, h*.24, 125)
            self.canvas.create_oval(cx-r-35, cy-r, cx+r-35, cy+r, fill="#d8b6a1", outline="")
            self.canvas.create_arc(cx-r+35, cy-r+20, cx+r+35, cy+r+20, start=0, extent=180, fill="#8e9b83", outline="")
            self.canvas.create_rectangle(cx-r-45, cy+8, cx+r+45, cy+14, fill=INK, outline="")
            self.canvas.create_text(cx, cy+r+48, text="An ordinary scene.\nAn extraordinary possibility.", fill=INK, font=("Georgia", 22), justify="center")
            self.canvas.create_text(cx, cy+r+108, text="OPEN A PHOTOGRAPH TO BEGIN   ↗", fill=CORAL, font=("Segoe UI", 10))
            return
        # Only build preview rasters when the source, dimensions or zoom change.
        scale = min((w-36)/self.source.width, (h-36)/self.source.height)*self.zoom
        pw, ph = max(1, round(self.source.width*scale)), max(1, round(self.source.height*scale))
        key = (id(self.source), id(self.result), pw, ph)
        if key != self._thumb_key:
            self._original_preview = self.source.resize((pw, ph), Image.Resampling.LANCZOS)
            self._result_preview = self.result.resize((pw, ph), Image.Resampling.LANCZOS) if self.result else None
            self._thumb_key = key
        mode = self.view_mode if self.result else "original"
        preview = self._result_preview if mode == "result" else self._original_preview
        if mode == "compare":
            cut = round(pw*self.split)
            preview = self._result_preview.copy()
            preview.paste(self._original_preview.crop((0, 0, cut, ph)), (0, 0))
        x, y = (w-pw)/2, (h-ph)/2
        self.display_rect = (x, y, pw, ph)
        self.canvas.create_rectangle(x+5, y+6, x+pw+5, y+ph+6, fill="#d2c8ba", outline="")
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        if mode == "original" and self.full_scene_controls():
            self.canvas.create_text(w/2, 14, anchor="n", text="FULL SCENE · A new image will be created; this photo is not used", fill=CORAL, font=("Segoe UI", 10, "bold"))
        elif mode == "original":
            px, py, bw, bh = self.placement
            x0, y0, x1, y1 = x+px*pw, y+py*ph, x+(px+bw)*pw, y+(py+bh)*ph
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=PAPER, width=4)
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=CORAL, width=2, dash=(7, 4))
            for hx, hy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                self.canvas.create_rectangle(hx-5, hy-5, hx+5, hy+5, fill=PAPER, outline=CORAL, width=2)
            if y0 >= 24:
                self.canvas.create_rectangle(x0, y0-23, x0+119, y0, fill=CORAL, outline="")
                self.canvas.create_text(x0+60, y0-12, text="OBJECT PLACEMENT", fill=PAPER, font=("Segoe UI", 8))
        elif mode == "compare":
            sx = x+pw*self.split
            self.canvas.create_line(sx, max(0, y), sx, min(h, y+ph), fill=PAPER, width=2)
            self.canvas.create_oval(sx-15, h/2-15, sx+15, h/2+15, fill=PAPER, outline=CORAL, width=2)
            self.canvas.create_text(sx, h/2, text="↔", fill=CORAL, font=("Segoe UI", 16))
            for label, lx, anchor in (("ORIGINAL", max(24, x+14), "nw"), ("RESULT", min(w-24, x+pw-14), "ne")):
                self.canvas.create_text(lx, max(14, y+14), text=label, anchor=anchor, fill=PAPER, font=("Segoe UI", 10, "bold"))

    def set_view(self, mode):
        if self.busy or (mode != "original" and self.result is None):
            return
        self.view_mode = mode
        self.show_original = mode == "original"
        self.render()
        self.update_buttons()

    def toggle(self):
        self.set_view("original" if self.view_mode != "original" else "result")

    def wipe_changed(self, value):
        self.split = float(value)/100
        if self.result is not None:
            self.view_mode, self.show_original = "compare", False
            self.render()
            self.update_buttons()

    def change_zoom(self, factor):
        if self.source is not None:
            self.zoom = max(1.0, min(2.5, self.zoom*factor))
            self.zoom_text.config(text="Fit" if self.zoom == 1 else f"{self.zoom:.1f}×")
            self.render()

    def fit(self):
        self.zoom = 1.0
        self.zoom_text.config(text="Fit")
        self.render()

    def hit(self, event):
        if not self.display_rect:
            return None
        x, y, w, h = self.display_rect
        if not (x <= event.x <= x+w and y <= event.y <= y+h):
            return None
        px, py, pw, ph = self.placement
        for index, (hx, hy) in enumerate(((px, py), (px+pw, py), (px, py+ph), (px+pw, py+ph))):
            if abs(event.x-(x+hx*w)) <= 10 and abs(event.y-(y+hy*h)) <= 10:
                return ("resize", index)
        a, b = self.coordinate(event)
        return ("move", None) if px <= a <= px+pw and py <= b <= py+ph else ("draw", None)

    def canvas_cursor(self, event):
        if self.full_scene_controls() and self.view_mode == "original":
            self.canvas.config(cursor="arrow")
            return
        hit = self.hit(event)
        cursor = "sb_h_double_arrow" if self.view_mode == "compare" and self.result else "crosshair"
        if self.view_mode == "original" and hit and not self.busy:
            cursor = "fleur" if hit[0] == "move" else "sizing" if hit[0] == "resize" else "crosshair"
        self.canvas.config(cursor=cursor)

    def begin_box(self, event):
        if self.busy or self.source is None or not self.display_rect:
            return
        self.canvas.focus_set()
        if self.view_mode == "compare" and self.result:
            self._gesture = ("compare",)
            self.move_box(event)
            return
        if self.view_mode != "original":
            return
        if self.full_scene_controls():
            return
        hit = self.hit(event)
        if hit is None:
            return
        point = self.coordinate(event)
        if hit[0] == "resize":
            x, y, w, h = self.placement
            opposite = ((x+w, y+h), (x, y+h), (x+w, y), (x, y))[hit[1]]
            self._gesture = ("resize", opposite)
        else:
            self._gesture = (hit[0], point, list(self.placement))

    def move_box(self, event):
        if not self._gesture or self.busy:
            return
        point = self.coordinate(event)
        mode = self._gesture[0]
        if mode == "compare":
            self.split = point[0]
            self.compare_value.set(self.split*100)
            self.render()
            return
        anchor = self._gesture[1]
        box = moved_box(self._gesture[2], point[0]-anchor[0], point[1]-anchor[1]) if mode == "move" else resized_box(anchor, point)
        if box:
            self.placement = box
            self.placement_label()
            self.render()

    def end_box(self, event):
        self.move_box(event)
        self._gesture = None

    def nudge(self, dx, dy):
        if self.source is not None and self.view_mode == "original" and not self.busy and not self.full_scene_controls():
            self.placement = moved_box(self.placement, dx, dy)
            self.placement_label()
            self.render()
        return "break"

    def placement_label(self):
        if hasattr(self, "box_text"):
            self.box_text.config(text="Placement  %.0f%%, %.0f%%  /  %.0f%% × %.0f%%" % tuple(v*100 for v in self.placement))

    def reset_placement(self):
        if self.busy:
            return
        self.view_mode = "original"
        super().reset_placement()
        self.placement_label()
        self.update_buttons()

    def load_image(self, path):
        if self.busy:
            return
        old = self.source
        super().load_image(path)
        if self.source is not old:
            self.receipt, self.active_history = None, None
            self.view_mode = "original"
            self.fit()
            self.update_context()
            self.draw_history()
            self.status.config(text="Scene opened. Draw a box, describe an object, and generate.")

    def generate_shortcut(self, event=None):
        tab = self.tabs.tab(self.tabs.select(), "text")
        button = self.render_button if tab == "3D render" else self.generate if tab == "Create" else None
        if button and button.cget("state") == "normal":
            button.invoke()
        return "break"

    def use_prompt(self, name):
        if self.busy:
            return
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", (SCENE_EXAMPLES if self.creation_mode.get() == "Full scene" else EXAMPLES)[name])
        self.prompt.focus_set()

    def submit(self):
        if self.busy or self.starting:
            self.status.config(text="A job or backend startup is already in progress. Please wait.")
            return
        if not self.ready:
            self.start_backend()
            return
        if not self.connected:
            self.auth_dialog()
            return
        if self.source is None and self.creation_mode.get() != "Full scene":
            self.open_image()
            return
        self.check_scene_context()

    def submit_after_context(self):
        self.view_mode = "original"
        self.active_history = None
        super().submit()
        self.update_context()

    def check_scene_context(self):
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            base.messagebox.showerror("Prompt needed", "Describe what you want to create.")
            return
        if self.creation_mode.get() == "Full scene":
            self.show_scene_advice(advise(prompt, prompt, "requested scene, not an analyzed photo"))
            return
        preview = self.source.copy()
        preview.thumbnail((512, 512))
        buffer = io.BytesIO(); preview.save(buffer, format="PNG")
        key = hashlib.sha256(buffer.getvalue()).hexdigest()
        if key in self._caption_cache:
            self.show_scene_advice(advise(prompt, self._caption_cache[key], "cached local photo caption (estimated)"))
            return
        payload = json.dumps({"prompt": prompt, "image": base64.b64encode(buffer.getvalue()).decode()})
        self.busy = True
        self.status.config(text="Checking scene context locally. No generation job has been queued…")
        self.update_buttons()
        def work():
            if not self.project:
                raise RuntimeError("Project folder is unavailable.")
            result = subprocess.run([base.docker_path(), "compose", "exec", "-T", "worker", "python", "scripts/check_context.py"],
                cwd=self.project, input=payload, text=True, capture_output=True, timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode:
                raise RuntimeError("Scene checker needs the updated worker and cached caption model.")
            return json.loads(result.stdout.strip().splitlines()[-1])
        def done(value, error):
            self.busy = False
            self.update_buttons()
            if error or value.get("error"):
                description = simpledialog.askstring("Describe the scene", "Automatic scene captioning is unavailable. No image was sent online.\nDescribe the actual photo (for example: a classroom with desks and chairs).", parent=self)
                if not description:
                    self.status.config(text="Context check cancelled. Nothing queued.")
                    return
                value = advise(prompt, description)
            else:
                if len(self._caption_cache) >= 4:
                    self._caption_cache.pop(next(iter(self._caption_cache)))
                self._caption_cache[key] = value["scene_description"]
            self.show_scene_advice(value)
        self.background(work, done)

    def show_scene_advice(self, advice):
        dialog = tk.Toplevel(self)
        dialog.title("Scene compatibility")
        dialog.configure(bg=BG)
        dialog.geometry("720x700")
        dialog.transient(self); dialog.grab_set()
        self.label(dialog, "Check the scene before generating", 18, INK).pack(padx=22, pady=18)
        self.label(dialog, "Scene description (you can correct this estimate):", 11, MUTED).pack(anchor="w", padx=22)
        description = tk.Text(dialog, height=3, wrap="word", font=("Segoe UI", 11))
        description.pack(fill="x", padx=22, pady=8)
        description.insert("1.0", advice["scene_description"])
        self.label(dialog, advice["provenance"], 9, MUTED).pack(anchor="w", padx=22)
        self.label(dialog, advice.get("evidence", ""), 10, MUTED, wraplength=660, justify="left").pack(fill="x", padx=22, pady=8)
        explanation = self.label(dialog, advice["explanation"], 11, CORAL, wraplength=610, justify="left")
        explanation.pack(fill="x", padx=22, pady=12)
        options = tk.Frame(dialog, bg=BG); options.pack(fill="x", padx=22)
        def choose(item):
            dialog.destroy()
            self.creation_mode.set("Full scene")
            self.change_creation_mode()
            self.prompt.delete("1.0", "end"); self.prompt.insert("1.0", item["prompt"])
            self.status.config(text="Suggested background selected. Review the new full-scene prompt, then generate.")
        def refresh():
            updated = advise(self.prompt.get("1.0", "end").strip(), description.get("1.0", "end").strip(), "user-confirmed description")
            explanation.config(text=updated["explanation"])
            for child in options.winfo_children(): child.destroy()
            for item in updated["backgrounds"][:3]:
                self.button(options, "Use background: " + item["label"], lambda v=item: choose(v)).pack(fill="x", pady=3)
        self.button(dialog, "Recheck description", refresh).pack(padx=22, pady=4)
        for item in advice["backgrounds"][:3]:
            self.button(options, "Use background: " + item["label"], lambda v=item: choose(v)).pack(fill="x", pady=3)
        self.label(dialog, "Background choices create a new full scene and replace the original environment.\nThese are advisory checks, not a guarantee of realism.", 9, MUTED, wraplength=610).pack(padx=22, pady=12)
        def proceed():
            dialog.destroy()
            self.submit_after_context()
        self.button(dialog, "Continue with my scene", proceed).pack(side="left", padx=22, pady=15)
        self.button(dialog, "Cancel", dialog.destroy).pack(side="right", padx=22, pady=15)

    def generation_action(self):
        if self.busy:
            return "Creating your scene…", "Your job is running. Follow its progress below."
        if self.starting:
            return "Starting backend…", "Waiting for local services. Keep Docker Desktop running."
        if not self.ready:
            return "Start backend to generate  →", "Step 1: start the local backend. Docker Desktop must be running."
        if not self.connected:
            return "Sign in to generate  →", "Step 2: sign in or create a local account. Your credentials stay on this computer."
        if self.source is None and self.creation_mode.get() != "Full scene":
            return "Open a scene to continue  →", "Choose a photograph for Add object, or select Full scene to generate without one."
        return "Generate scene  ↗", "Ready. Describe your scene above. Seed is optional: leave it blank for a new variation."

    def validate_seed_text(self, value):
        if value == "" or (value.isascii() and value.isdigit() and len(value) <= 10 and int(value) <= 2**32-1):
            return True
        notice = "Seed accepts only 0–4294967295, or leave it blank. Put your description in the prompt box above."
        if hasattr(self, "generation_notice"):
            self.generation_notice.config(text=notice)
        if hasattr(self, "status"):
            self.status.config(text=notice)
        return False

    def full_scene_controls(self):
        return self.creation_mode.get() == "Full scene" and (not hasattr(self, "tabs") or self.tabs.tab(self.tabs.select(), "text") == "Create")

    def change_creation_mode(self, event=None):
        if self.busy:
            return
        self._prompt_drafts[self._last_creation_mode] = self.prompt.get("1.0", "end").strip()
        mode = self.creation_mode.get()
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", self._prompt_drafts[mode])
        self._last_creation_mode = mode
        self.update_buttons()
        self.render()

    def prepare_submission(self):
        if self.creation_mode.get() == "Full scene":
            self.source = Image.new("RGB", SCENE_SIZES[self.scene_aspect.get()], (128, 128, 128))
            self.fit()

    def generation_options(self):
        return {"mode": "full_scene" if self.creation_mode.get() == "Full scene" else "insert"}

    def got_result(self, data, error):
        if not error:
            self.view_mode = "result"
        super().got_result(data, error)
        if not error and self.result is not None:
            self.history.append({"source": self.source, "result": self.result, "bytes": self.result_bytes,
                                 "receipt": self.receipt, "placement": list(self.placement),
                                 "prompt": self.prompt.get("1.0", "end").strip(), "profile": self.profile.get(),
                                 "model_path": self.model_path, "render_quality": self.render_quality.get()})
            # Bound RAM use for large photographs; entries are session-only.
            def memory():
                return sum((item["source"].width*item["source"].height+item["result"].width*item["result"].height)*3+len(item["bytes"]) for item in self.history)
            while len(self.history) > 4 or (len(self.history) > 1 and memory() > 128*1024*1024):
                self.history.pop(0)
            self.active_history = len(self.history)-1
            self.draw_history()
            self.update_context()
            self.update_buttons()
            spatial = ((self.receipt or {}).get("result_metadata") or {}).get("spatial_check") or {}
            if spatial.get("status") in {"mismatch", "uncertain", "unavailable"}:
                self.status.config(text="Image generated, but left/right placement is NOT verified. See the context panel before saving.")

    def draw_history(self):
        for child in self.history_strip.winfo_children():
            child.destroy()
        self._history_photos = []
        if not self.history:
            self.label(self.history_strip, "Your generated studies will appear here. Save favourites before closing.", 10, MUTED).pack(anchor="w", pady=20)
            return
        for i, item in enumerate(self.history):
            preview = item["result"].copy()
            preview.thumbnail((72, 55))
            image = ImageTk.PhotoImage(preview)
            self._history_photos.append(image)
            b = self.button(self.history_strip, f"  Study {i+1:02d}", lambda index=i: self.restore_history(index))
            b.config(image=image, compound="left", padx=6, pady=4, bg=PAPER if i == self.active_history else PANEL,
                     state="disabled" if self.busy else "normal")
            b.pack(side="left", padx=(0, 8))

    def restore_history(self, index):
        if self.busy:
            return
        item = self.history[index]
        self.source, self.result, self.result_bytes = item["source"], item["result"], item["bytes"]
        self.receipt, self.placement = item["receipt"], list(item["placement"])
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", item["prompt"])
        self.profile.set(item["profile"])
        meta = (self.receipt or {}).get("result_metadata") or {}
        self.creation_mode.set("Full scene" if meta.get("mode") == "full_scene" else "Add object")
        self._last_creation_mode = self.creation_mode.get()
        if meta.get("mode") == "path_traced_3d":
            self.model_path = item.get("model_path")
            self.model_notice.config(text=self.model_path.name if self.model_path else "Import a model to render again")
            self.render_quality.set(item.get("render_quality", "Studio · 64 samples"))
            for name, value in (meta.get("settings") or {}).items():
                if name in self.render_values:
                    self.render_values[name].set(value)
        self.seed.delete(0, "end")
        if meta.get("seed") is not None:
            self.seed.insert(0, str(meta["seed"]))
        self.active_history = index
        self.show_original, self.view_mode = False, "result"
        self.placement_label()
        self.fit()
        self.draw_history()
        self.update_context()
        self.update_buttons()
        self.status.config(text="Study restored. Compare, save, or use this result as your next scene.")

    def reuse_result(self):
        if self.busy or self.result is None:
            return
        self.source = self.result.copy()
        self.result = self.result_bytes = self.receipt = None
        self.active_history = None
        if self.creation_mode.get() == "Full scene":
            self.creation_mode.set("Add object")
            self.change_creation_mode()
        self.seed.delete(0, "end")
        self.reset_placement()
        self.fit()
        self.update_context()
        self.draw_history()
        self.update_buttons()
        self.status.config(text="Result is now your scene. Choose a new placement to add another object.")

    def update_context(self):
        if not hasattr(self, "context_text"):
            return
        meta = (self.receipt or {}).get("result_metadata") or {}
        blocks = []
        if self.source:
            scope = "Entire frame generated from a prompt; no source pixels used." if meta.get("mode") == "full_scene" else "Original preserved outside the placement region."
            blocks.append(("YOUR CANVAS", f"{self.source.width} × {self.source.height} pixels\n{scope}"))
        if meta.get("mode") == "path_traced_3d":
            blocks.extend((("TRUE 3D RENDER", f"{meta.get('renderer')} {meta.get('blender_version', '')}\nDevice: {meta.get('device')}\n{meta.get('samples')} samples · up to {meta.get('max_bounces')} light bounces\nModel: {meta.get('model_file')}"),
                           ("GEOMETRY & SHADOWS", f"{meta.get('mesh_objects')} mesh objects · {meta.get('vertices', 0):,} vertices\nPhysically rendered materials and Cycles contact shadows on an estimated support plane."),
                           ("WHAT IS ESTIMATED", "The photo is a 2D backdrop. Camera elevation, lighting and support plane need matching. Existing objects in the photo are not 3D occluders. Reflections do not reconstruct the photographed room.")))
        elif meta:
            if meta.get("mode") == "full_scene":
                blocks.append(("FULL SCENE", "Generated with a dedicated RealVisXL V5 text-to-image model. Fine detail uses at least 50 denoising steps. Depth and lighting describe the new scene, not a source photograph."))
            spatial = meta.get("spatial_check") or {}
            if spatial:
                details = "\n".join(c["reason"] for c in spatial.get("checks", [])) or spatial.get("reason", "")
                blocks.append(("LEFT / RIGHT CHECK: " + spatial.get("status", "unknown").upper(), "Directions use your viewpoint.\n" + details))
            light = meta.get("lighting") or {}
            depth = meta.get("insertion_support_inverse_depth")
            direction = light.get("direction_xy")
            if direction and len(direction) == 2:
                dx, dy = direction
                where = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("bottom" if dy > 0 else "top")
                conf = light.get("direction_confidence", 0)
                blocks.append(("LIGHT ESTIMATE", f"Brighter toward the {where}.\nDirection confidence: {conf:.0%}\nAppearance estimate; not a measured light source."))
            if depth is not None:
                blocks.append(("DEPTH & OCCLUSION", f"Relative support depth: {depth:.2f}\n{meta.get('protected_pixels_working', 0):,} working pixels protected by foreground occlusion.\nDepth is relative, not distance in metres."))
            blocks.append(("THIS GENERATION", f"Seed: {meta.get('seed', 'unavailable')}\nQuality: {meta.get('quality', 'unavailable')}\nScene analysis cache: {'reused' if meta.get('scene_cache_hit') else 'fresh'}"))
            blocks.append(("INSPECT WITH YOUR EYE", "Check object shape, scale, surface contact, shadow direction and edges. A completed run does not certify realism or object identity."))
        else:
            blocks.extend((("CONTEXT, MADE VISIBLE", "After generation, this panel shows the actual lighting estimate, relative depth and occlusion information from your run."),
                           ("COMPOSE WITH INTENTION", "Choose a clear support surface. Keep the object's whole silhouette inside the box, with space around its base for a shadow."),
                           ("LOCAL BY DESIGN", "Images go to your local backend. Cached AI models run offline. Scene understanding and realism still have limitations.")))
        self.context_text.config(state="normal")
        self.context_text.delete("1.0", "end")
        for heading, body in blocks:
            self.context_text.insert("end", heading+"\n", "heading")
            self.context_text.insert("end", body+"\n\n", "body")
        self.context_text.config(state="disabled")

    def make_render_panel(self, parent):
        render_actions = tk.Frame(parent, bg=PAPER, padx=16, pady=10)
        render_actions.pack(side="bottom", fill="x")
        scroller = tk.Canvas(parent, bg=PAPER, highlightthickness=0)
        bar = ttk.Scrollbar(parent, orient="vertical", command=scroller.yview)
        bar.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        scroller.configure(yscrollcommand=bar.set)
        form = tk.Frame(scroller, bg=PAPER, padx=16, pady=12)
        window = scroller.create_window(0, 0, anchor="nw", window=form)
        form.bind("<Configure>", lambda e: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda e: scroller.itemconfigure(window, width=e.width))
        self.label(form, "REAL GEOMETRY / REAL LIGHT PATHS", 8, CORAL).pack(anchor="w")
        self.label(form, "Bring an object to life.", 16).pack(anchor="w", pady=(8, 10))
        self.blender_path = pathtrace.find_blender(self.project)
        self.renderer_notice = self.label(form, "Cycles renderer found · works offline" if self.blender_path else "Locate Blender to enable 3D rendering", 9, GREEN, wraplength=290, justify="left")
        self.renderer_notice.pack(anchor="w")
        self.locate_renderer = self.button(form, "Locate Blender…", self.choose_blender)
        self.locate_renderer.pack(fill="x", pady=6)
        row = tk.Frame(form, bg=PAPER)
        row.pack(fill="x")
        self.import_model = self.button(row, "Import GLB…", self.choose_model)
        self.import_model.pack(side="left", fill="x", expand=True)
        self.demo_model = self.button(row, "Sample mug", self.choose_demo)
        self.demo_model.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self.model_notice = self.label(form, "Choose a self-contained .glb model", 9, MUTED, wraplength=290, justify="left")
        self.model_notice.pack(anchor="w", pady=8)
        self.render_quality = ttk.Combobox(form, state="readonly", values=["Preview · 32 samples", "Studio · 64 samples", "Final · 128 samples"], font=("Segoe UI", 10))
        self.render_quality.set("Studio · 64 samples")
        self.render_quality.pack(fill="x", pady=5)
        self.render_values, self.render_sliders = {}, []
        for key, label, low, high, default in (("rotation", "Object rotation", -180, 180, -25),
              ("camera_elevation", "Camera elevation", 10, 75, 30),
              ("light_angle", "Light direction (−90 = left)", -180, 180, -55),
              ("softness", "Light size / shadow softness", .3, 6, 3),
              ("exposure", "Exposure", -2, 2, 0)):
            self.label(form, label, 9, MUTED).pack(anchor="w", pady=(8, 0))
            variable = tk.DoubleVar(value=default)
            self.render_values[key] = variable
            slider = tk.Scale(form, from_=low, to=high, resolution=.1 if key in {"softness", "exposure"} else 1,
                              orient="horizontal", variable=variable, bg=PAPER, fg=INK, troughcolor=PANEL,
                              activebackground=CORAL, highlightthickness=0, bd=0, font=("Segoe UI", 8),
                              sliderrelief="flat", sliderlength=18)
            slider.pack(fill="x")
            self.render_sliders.append(slider)
        self.label(form, "Draw placement on Original. Match the camera angle and light to the photo. Shadows stay inside the placement box.", 9, MUTED, wraplength=290, justify="left").pack(anchor="w", pady=10)
        self.render_button = self.button(render_actions, "Path trace object  ↗", self.submit_render, True)
        self.render_button.pack(fill="x", pady=4)
        actions = tk.Frame(render_actions, bg=PAPER)
        actions.pack(fill="x")
        self.cancel_render_button = self.button(actions, "Cancel", self.cancel)
        self.cancel_render_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.save_render_button = self.button(actions, "Save PNG ↓", self.save_image)
        self.save_render_button.pack(side="left", fill="x", expand=True)
        self.label(form, "Cycles traces rays through real geometry with up to 8 light bounces. The photograph remains a flat backdrop; matching is approximate.", 9, MUTED, wraplength=290, justify="left").pack(anchor="w", pady=10)
        for child in (form, *form.winfo_children()):
            if not isinstance(child, (tk.Scale, ttk.Combobox)):
                child.bind("<MouseWheel>", lambda e: scroller.yview_scroll(-1 if e.delta > 0 else 1, "units"), add="+")

    def choose_blender(self):
        if self.busy:
            return
        path = base.filedialog.askopenfilename(title="Choose Blender's blender.exe", filetypes=[("Blender", "blender.exe")])
        if path:
            self.blender_path = Path(path)
            self.renderer_notice.config(text="Renderer selected · no internet required")
            self.update_buttons()

    def choose_model(self):
        if self.busy:
            return
        path = base.filedialog.askopenfilename(title="Import a self-contained GLB object", filetypes=[("3D model", "*.glb")])
        if path:
            self.set_model(path)

    def set_model(self, path):
        try:
            self.model_path = pathtrace.validate_glb(path)
            self.model_notice.config(text=self.model_path.name)
            self.update_buttons()
        except (ValueError, OSError) as exc:
            base.messagebox.showerror("Cannot import model", str(exc))

    def choose_demo(self):
        if self.project and not self.busy:
            self.set_model(self.project/"scenes/gallery-ceramic-mug.glb")

    def submit_render(self):
        if self.busy or self.source is None or self.model_path is None or not self.blender_path:
            return
        self.render_cancel.clear()
        settings = {name: value.get() for name, value in self.render_values.items()}
        quality = self.render_quality.get().split(" · ")[0]
        settings.update({"samples": {"Preview": 32, "Studio": 64, "Final": 128}[quality],
                         "max_side": {"Preview": 512, "Studio": 1024, "Final": 1536}[quality],
                         "quality": quality, "bounces": 8, "seed": 42})
        source, model, placement, blender = self.source, self.model_path, list(self.placement), self.blender_path
        self.busy, self._rendering = True, True
        self.job = "local-cycles-render"
        self.result = self.result_bytes = self.receipt = None
        self.view_mode, self.show_original, self.active_history = "original", True, None
        self.started = time.monotonic()
        self.progress["value"] = 0
        self.update_context()
        self.render()
        self.update_buttons()
        def progress(stage, percent):
            self.events.put((show_progress, (stage, percent), None))
        def show_progress(value, error):
            if self._rendering:
                self.status.config(text=f"{value[0]} · {int(time.monotonic()-self.started)} seconds")
                self.progress["value"] = value[1]
        def done(data, error):
            self._rendering, self.job = False, None
            self.got_result(data, error)
        self.background(lambda: pathtrace.render_object(source, model, placement, settings, blender, self.render_cancel, progress), done)

    def cancel(self):
        if self._rendering:
            self.render_cancel.set()
            self.status.config(text="Stopping the local renderer…")
        else:
            super().cancel()

    def close(self):
        if self._rendering:
            if not base.messagebox.askyesno("3D render in progress", "Cancel the local 3D render and close the studio?"):
                return
            self.render_cancel.set()
            # Wait asynchronously for the worker to terminate Blender and clean up.
            def close_when_stopped():
                if self._rendering:
                    self.after(100, close_when_stopped)
                else:
                    self.destroy()
            self.after(100, close_when_stopped)
            return
        super().close()

    def update_buttons(self):
        super().update_buttons()
        if not hasattr(self, "reuse"):
            return
        full = self.creation_mode.get() == "Full scene"
        action, notice = self.generation_action()
        self.generate.config(state="disabled" if self.busy or self.starting else "normal", text=action)
        self.generation_notice.config(text=notice)
        self.mode_picker.config(state="disabled" if self.busy else "readonly")
        self.scene_aspect.config(state="readonly" if full and not self.busy else "disabled")
        self.mode_info.config(text="Create an entire image from your prompt. No photo needed; uploaded photos are ignored." if full else "Add an object to your photograph. Canvas shape follows the photo.")
        self.placement_help.config(text="Describe the environment, subjects, light and camera. Left/right mean YOUR viewpoint. Fine detail uses 50+ steps." if full else "Place the bottom of your box on a surface. Leave room around the object for its shadow.")
        if full:
            self.box_text.config(text="New canvas: %d × %d pixels" % SCENE_SIZES[self.scene_aspect.get()])
        else:
            self.placement_label()
        if hasattr(self, "render_button"):
            self.render_button.config(state="normal" if self.source is not None and self.model_path and self.blender_path and not self.busy else "disabled")
            self.cancel_render_button.config(state="normal" if self.busy and self.job else "disabled")
            self.save_render_button.config(state="normal" if self.result_bytes else "disabled")
            for widget in (self.locate_renderer, self.import_model, self.demo_model, *self.render_sliders):
                widget.config(state="disabled" if self.busy else "normal")
            self.render_quality.config(state="disabled" if self.busy else "readonly")
        self.reuse.config(state="normal" if self.result and not self.busy else "disabled")
        self.reset_button.config(state="disabled" if self.busy or self.source is None or self.full_scene_controls() else "normal")
        self.prompt.config(state="disabled" if self.busy else "normal")
        self.seed.config(state="disabled" if self.busy else "normal")
        self.profile.config(state="disabled" if self.busy else "readonly")
        for button in getattr(self, "side_buttons", []):
            button.config(state="disabled" if self.busy or full or self.source is None else "normal")
        self.wipe.config(state="normal" if self.result and not self.busy else "disabled")
        for b in self.example_buttons:
            b.config(state="disabled" if self.busy else "normal")
        for mode, b in self.view_buttons.items():
            b.config(state="disabled" if self.busy or (mode != "original" and self.result is None) else "normal",
                     fg=CORAL if mode == self.view_mode else INK)
        for b in self.history_strip.winfo_children():
            if isinstance(b, tk.Button):
                b.config(state="disabled" if self.busy else "normal")
        self.canvas_hint.config(text="FULL SCENE · no photograph or placement needed" if self.full_scene_controls() and self.result is None else
                                "DRAG the divider or use the slider to compare" if self.view_mode == "compare" else
                                "Inspect scale, contact shadows and edges · compare before saving" if self.view_mode == "result" else
                                "DRAW a box · DRAG inside to move · CORNERS to resize")

    def animate(self):
        self._phase += 1
        active = self.busy or self.starting
        if active:
            dots = "." if self.reduced_motion.get() else "."*(1+self._phase%3)
            self.generate.config(text="Creating your scene"+dots if self.busy else "Preparing studio"+dots)
        else:
            self.generate.config(text=self.generation_action()[0])
        self.after(480, self.animate)

    def destroy(self):
        # Cancel UI animations and polling before destroying the interpreter.
        for timer in self.tk.splitlist(self.tk.call("after", "info")):
            self.after_cancel(timer)
        super().destroy()


def main(image_path=None, self_test_report=None):
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    studio = GalleryStudio()
    if self_test_report is not None:
        studio.withdraw()
        try:
            from desktop.verify_package import verify
            report = verify(studio)
            Path(self_test_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            studio.destroy()
        return
    if image_path:
        studio.load_image(image_path)
    studio.mainloop()


if __name__ == "__main__":
    main(image_path=sys.argv[1] if len(sys.argv) == 2 else None)
