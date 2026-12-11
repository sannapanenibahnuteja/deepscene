# Gallery 3.2 verification - 11 December 2026

## Real image tests

Hardware: NVIDIA RTX 3070 Laptop GPU, 8 GB VRAM. Model: `SG161222/RealVisXL_V5.0`, fp16 with CPU offload. 1024 x 768, Fine detail, 50 DPM++ 2M Karras steps, guidance 5.0.

Both initial tests ran in a Docker container with `--network none`, using only cached model weights.

- Living room, seed 42: 51.4 seconds including model loading and scene analysis. Visual inspection found plausible materials, perspective, lighting and sofa contact. Window on viewer left and sofa on viewer right were detected and visually confirmed. Extra windows appear on the right; exact counts are not guaranteed.
- Elephant, seed 123: 37.1 seconds. Visually plausible skin texture, light, ground contact and habitat. The requested waterhole is missing. Do not interpret this as perfect prompt compliance or a general anatomy evaluation.

The normal local API workflow also completed successfully. Its living-room PNG is SHA256-identical to the visually inspected offline run. See `examples/full-scene-verified-left.png` and `examples/full-scene-verified-elephant.png`, with JSON receipts beside each.

## Captioning and compatibility

Real local BLIP captions:
- Input table photo: `a wooden table and chairs in a room`.
- Previous living-room example: `a living room with a couch and a coffee table`.

Both descriptions triggered an elephant/indoor-space caution with habitat, clearance and scale explanations and alternative backgrounds. The exact stdin caption command called by the GUI was tested in the running offline worker. Captioning was tested on these two photographs, not a comprehensive scene dataset.

The old living-room image was correctly flagged for a window on the right when the prompt requested the left. The new scene passed both window-left and sofa-right checks. Direction-check unit tests cover uncertain detections, stronger contradictory detections and avoiding relative-direction phrases.

## Software checks

- 69 backend/API/worker/context/spatial/routing tests passed.
- 13 native interface checks passed in isolated Python processes, including compatibility-background selection, caption reuse, left/right placement, job lifecycle and full-scene submission.
- Repeated Tk interpreter creation in a single test process intermittently failed while reading installed Tcl resources; isolated interface checks passed.
- PyInstaller built `dist/DeepScene-Gallery-3.2.exe` (about 20 MB). The desktop automation helper failed before opening the executable with `accessibility window-opened handler did not become ready`; an automated packaged-window inspection was therefore not completed. This is distinct from the passing source-interface tests and successful build.

## Limits

This is a practical quality improvement, not a guarantee of photorealism. Rules are explicit, captions and detections can be wrong, and unknown cases remain unverified. Direction correction makes at most one extra candidate; it never silently mirrors the image or enters a retry loop. General physical reasoning, exact counts and arbitrary spatial relationships remain unsolved.

## Packaging fix: Gallery 3.2.1

The 3.2 executable failed at startup because `desktop/app.py` shadowed the backend `app` package. Version 3.2.1 builds from the root-level `launch_studio.py`, uses explicit `desktop` package imports and removes the ambiguous bare `import app` fallback.

The actual frozen EXE passed its startup test from the Windows temporary directory, outside the source checkout. It created a Tk window and controls, resolved `app` as the backend package and `desktop.app` as the client module, tested both placement directions, opened the compatibility dialog, switched to Full scene and exited without queueing a job. The build script now requires this packaged test to pass. No model or Docker changes are needed for this frontend correction.

Replacement: `dist/DeepScene-Gallery-3.2.1.exe`.
