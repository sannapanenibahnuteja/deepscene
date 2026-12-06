# Gallery Studio verification — 6 December 2026

## Automated checks

- 44 Linux inference/compositing tests passed with networking disabled, including full-frame generation, model cleanup, depth, segmentation and foreground extraction.
- 61 Windows API, job lifecycle, security/storage and local-renderer tests passed.
- 14 desktop interaction tests passed in isolated Windows processes. Fresh processes avoid intermittent host Tcl reinitialization failures seen when repeatedly constructing Tk interpreters in one test process.

Unit tests stub neural/renderer boundaries where appropriate. The real runs below are separate evidence, not synthetic test outputs.

## Full-scene generation

`examples/full-scene-living-room.png` was produced through the real local HTTP API and worker with cached RealVisXL weights, with no source photo. Settings: seed 42, 28 DPM++ 2M steps, guidance 5, detail quality, 1024×768. Worker metadata reports `source_pixels_used: false` and total pipeline time 34.252 seconds. The worker remained on the internal offline Docker network.

Visual inspection: coherent cream sofa, wooden coffee table, rug, plant, walls and window; plausible material texture and natural lighting. The prompt asked for windows on the left, but the image has its window on the right. Thus this is evidence of whole-scene generation and plausible appearance, not perfect spatial instruction following or physical scene reconstruction.

## Cycles 3D rendering

`examples/path-traced-mug.png` was rendered from the included `scenes/gallery-ceramic-mug.glb` using real Blender 4.5.9 LTS Cycles, OptiX on the RTX 3070 Laptop GPU, 64 samples, eight maximum bounces and 1024×1024 working resolution. The measured run took 14 seconds. The output is 1254×1254 after compositing onto the source kitchen photo. A pixel comparison found zero changes outside placement (x=.38, y=.52, width=.28, height=.35).

Visual inspection: intact cup and handle geometry, smooth ceramic appearance, coherent contact and cast shadow. The photo remains a 2D backdrop; the camera, support plane and lighting are approximations, and existing photo objects do not automatically provide 3D occlusion or room reflections.

The two modes serve different purposes: full-scene diffusion creates a 2D image; Cycles traces real 3D geometry. Neither is presented as universally accurate scene understanding.
