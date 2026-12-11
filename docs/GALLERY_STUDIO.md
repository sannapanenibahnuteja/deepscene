# DeepScene Gallery Studio

**Current executable: `dist/DeepScene-Gallery-3.2.1.exe`.** Version 3.2.1 fixes the packaged startup import conflict. It also retains the Generate button fix: the main button now offers **Start backend**, **Sign in**, or **Open a scene** when that step is needed, then becomes **Generate scene**. A visible message above it explains the next step. It is disabled only while startup or a job is in progress. Seed accepts a whole number from 0 to 4294967295, or blank; descriptions belong in the prompt box. If upgrading, save any wanted results and close the older window before using 3.2.1.

The current Windows interface uses a warm gallery palette: cream, dark ink and coral, with animated hover feedback and a Reduce motion option. **Create** offers **Add object** and **Full scene** using the local AI backend. **3D render** imports real objects and uses Blender Cycles path tracing locally.

## Generate a whole scene without a photo

1. Open Docker Desktop, launch `dist/DeepScene-Gallery-3.2.1.exe`, click **Start backend**, and sign in to your local account.
2. In **Create**, switch **Add object** to **Full scene**.
3. Choose **Landscape**, **Square** or **Portrait**. You do not need to upload a photo.
4. Describe the entire scene: environment, furniture or subjects, materials, lighting and camera view. Choose quality and optionally a seed.
5. Click **Generate scene**, inspect the image, then **Save PNG**.
6. To add an object afterward, click **Use result as next scene**. The app switches back to **Add object** so you can draw a placement box.

Example prompts:

- `A sunlit minimalist living room, a cream linen sofa, a low oak coffee table, a textured wool rug, one leafy plant, tall windows on the left, warm neutral walls, architectural interior photograph, natural daylight, no people`
- `A peaceful glass greenhouse with leafy plants, a stone path and a small wooden bench, soft morning sunlight, realistic photograph, no people`
- `A cozy mountain cabin interior with a stone fireplace, wool armchairs and large windows overlooking a snowy pine forest, warm evening light, realistic architectural photograph`

Full scene uses a dedicated four-channel RealVisXL V5 text-to-image model. Fine detail uses at least 50 DPM++ 2M Karras steps; Balanced uses at least 35 and Draft at least 20. Source pixels, insertion placement, source depth and source lighting are not used. It bypasses object extraction and compositing, then analyzes depth, segmentation and lighting in the newly generated image. This is full-frame diffusion with the existing model, not an extra downloaded text-to-image checkpoint. Realism, object counts and fine details remain model-dependent. It creates a 2D picture, not an editable 3D environment, and does not apply Cycles path tracing to AI pixels.

Canvas sizes are 1024×768, 1024×1024 and 768×1024. Draft and Balanced use smaller working resolutions and upscale to the chosen canvas size. Fine detail works up to the configured 1024-pixel limit. Original/result comparison in this mode compares against the blank starting canvas.

PowerShell alternative from the project folder:

```powershell
python scripts\smoke_api.py --mode full_scene --size 1024x768 --prompt "A sunlit minimalist living room with a cream sofa, oak coffee table and tall windows, architectural photograph, no people" --seed 42 --steps 28 --quality detail --output my-living-room.png
```

Use a new output filename for each test. The smoke script refuses to overwrite an existing result.

## True ray/path tracing: quickest test

This mode is installed on this computer and does not need Docker, a local account or an internet connection.

1. Open `C:\Users\banut\deepscene\dist\DeepScene-Gallery-3.2.1.exe` from File Explorer.
2. Click **Open scene** and select `C:\Users\banut\deepscene\scenes\kitchen-island-20261124.png`.
3. Open **3D render**, then click **Sample mug**. It imports the included original GLB mesh. For your own objects, choose **Import GLB**; textures and buffers must be embedded in a self-contained `.glb` file (up to 256 MB, two million vertices).
4. On **Original**, draw a box on the island. For the verified example, use approximately x=38%, y=52%, width=28%, height=35%. The object is fitted inside this space with room for its shadow.
5. Leave quality at **Studio · 64 samples**, rotation −25°, camera elevation 30°, light direction −55°, softness 3 and exposure 0. Click **Path trace object**.
6. Select **Compare**, inspect the result, then **Save PNG**. The save includes a JSON receipt with the actual renderer, device, samples, bounces and settings.

Preview renders at up to 512 pixels / 32 samples; Studio at 1024 / 64; Final at 1536 / 128. The final PNG has the source photo's dimensions, with the rendered layer resized if needed. Cycles uses up to eight light bounces and denoising, prefers supported GPU devices (OptiX on this computer), and uses CPU when no supported GPU is detected. The first run may take longer to initialize GPU kernels. Render controls remain visible; scroll the panel to access all lighting controls.

**What is physically rendered:** the imported geometry and PBR materials, ray intersections, light bounces, self-shadowing, reflections within the configured 3D scene, and a Cycles shadow catcher on an estimated support plane. Path tracing is a light-transport method built on ray tracing; this is not a filter applied to AI-generated pixels.

**What still needs matching:** the photograph is a flat backdrop, not a reconstructed 3D room. The camera is orthographic with adjustable elevation; light direction, light size and exposure are manual. Existing objects in the photo do not automatically occlude the 3D model, and reflections do not reproduce the photographed environment. Place objects on clear surfaces. Shadows are constrained to the placement region, so use a larger box if a shadow ends too soon. This is not a claim of fully recovered scene geometry or illumination.

The included sample is `scenes/gallery-ceramic-mug.glb`, generated from original geometry by `desktop/cycles_scene.py -- --create-demo <output.glb>` under Blender. Blender 4.5.9 LTS was downloaded from the [official release archive](https://download.blender.org/release/Blender4.5/), checked against its official SHA-256 file, and extracted to `tools/blender-4.5.9-windows-x64`. Its bundled licensing files remain with it. The ZIP SHA-256 was `41da973b9bf95bb312cbeff4d1982feb13259b43c821686b9bafea4dfe5477cf`.

Keep the `tools` directory with the project. On another computer, install a compatible Blender release and use **Locate Blender** if it is not found automatically. The EXE does not contain Blender or download it at startup. It starts a separate background renderer with factory settings and Python auto-execution disabled. Only the bundled rendering script is executed; `.blend` files and external GLB resources are not accepted. **Cancel** stops this local rendering process; closing during a 3D render asks to cancel and cleans up temporary files.

The verified local test is `dist/examples/path-traced-mug.png`: OptiX, 1024 × 1024 working render, 64 samples, eight maximum bounces, 14 seconds for the measured run. This is one timing observation, not a general performance guarantee. The output was visually inspected for geometry, contact and shadow coherence.

## Start and generate

1. Open Docker Desktop and wait for its engine to run.
2. Open `C:\Users\banut\deepscene\dist\DeepScene-Gallery-3.2.1.exe` in File Explorer. Keep the configured project folder and Docker model/data volumes.
3. Click **Start backend**, wait for **Backend ready**, then open **Local account** and sign in. First-time users can create a local account with a password of at least 12 characters; no verification email is sent.
4. Click **Open scene** and select a PNG, JPEG or WebP photo. Try `scenes/kitchen-island-20261124.png` or `photo.jpg` in the project folder.
5. On **Original**, draw a box around the space the entire object should occupy. Put the bottom of the box on a support surface and leave room for a shadow. Drag inside to move the box, or drag a corner to resize. Arrow keys nudge it when the canvas has focus.
6. Describe one object, choose quality, and click **Generate scene**. Fine detail uses 1024 pixels, 28 steps; elapsed time depends on hardware, scene and model-loading overhead.
7. Select **Compare**, then drag the divider or use the slider below the image. Check shape, scale, contact with the surface, shadows and edges. Use **+**, **−**, the mouse wheel or **Fit** to inspect the centre at different zoom levels.
8. Click **Save PNG**. This saves the complete generated image and a JSON receipt, regardless of the current comparison position.

The executable bundles the frontend and Python runtime. **AI Create** still requires Docker, the configured project, cached model weights and compatible NVIDIA GPU setup. **3D render** requires the separate local Blender renderer. The app does not download models or access cloud image services when opened. Existing offline setup instructions remain in [DESKTOP.md](DESKTOP.md).

## Explore without losing your place

- **Your explorations** keeps up to four successful studies in memory during this session, with a 128 MiB history budget (one large current study can exceed it). Selecting one restores its original, result, prompt, quality, seed and placement. Save favourites before closing; this is not persistent storage.
- **Use result as next scene** makes the current generated image your new input so you can add another object sequentially. The earlier study remains in the session gallery until evicted by its memory/count limit.
- **Scene cues** shows actual run metadata after generation: lighting direction/confidence estimates, relative support depth and protected foreground pixels. These are approximate scene cues, not semantic recognition, physical 3D reconstruction or certification of realism.
- **Cancel** targets only the current job. Cancellation can take a moment while a model operation finishes. Closing the window does not cancel generation or stop Docker.
- **Reduce motion** disables hover fades and cycling activity dots; backend progress remains visible.
- Shortcuts: **Ctrl+O** open, **Ctrl+S** save, **Ctrl+Enter** generate. Controls are disabled during a job to prevent duplicate submissions and mismatched settings.

## Test ideas

Use a fresh original or choose **Use result as next scene** deliberately. Adjust placement for the object, rather than using a large default box for every scene.

| Scene | Prompt | Check |
| --- | --- | --- |
| Wooden table (`photo.jpg`) | A small matte terracotta coffee mug resting on the wooden table, soft natural highlights, photorealistic | Handle shape, grounded base and soft shadow |
| Kitchen island | A single ripe pear resting on the gray stone kitchen island, subtle natural skin texture, photorealistic | Plausible size, texture and window-side lighting |
| Kitchen island | A small succulent in a handmade ceramic pot resting on the gray stone kitchen island, photorealistic | Plant silhouette, pot contact and edge blending |
| Table, playful panel demo | A small yellow rubber duck wearing a tiny black bow tie, resting on the wooden table, photographed in natural light | Recognisable duck, plausible scale and shadow; tiny accessories may be unreliable |

Leave seed blank for a new variation. A fixed seed is repeatable only with the same image, placement, settings and runtime. Prompt chips are editable suggestions, not verified guarantees. Inspect every generated image; complex arrangements can fail or lose details.

## Validation for this release

Desktop interaction regressions cover the new and existing interfaces: bounds and resizing, zoom coordinates, original/result comparison, submission and duplicate prevention, cancellation, expired sessions, session history, sequential editing and export. The 3D tests cover operation without Docker/authentication, setting restoration, GLB validation, external-resource rejection, cancellation cleanup and exact background preservation. API/renderer boundaries in unit tests are stubbed; the sample mug above was separately rendered with real Cycles/OptiX. No new AI image-quality benchmark is claimed.

To rebuild, activate a Python 3.22 environment with `desktop/requirements-build.txt`, then run `scripts/build_desktop.ps1`. Output: `dist/DeepScene-Gallery-3.2.1.exe`. The executable is locally built and unsigned.

## Context and direction checks

Before generation, review the local photo caption and compatibility advice. Suggested backgrounds switch to a new full scene. Common explicit viewer-left/right phrases are checked after full-scene generation, with at most one corrective candidate. Inspect warnings in the context panel. For insertion, use the Left / Center / Right buttons or draw the box directly. See [setup, examples and limitations](SCENE_CONTEXT.md).
