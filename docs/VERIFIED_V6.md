# DeepScene v6: verified image-insertion run

Tested on 15 October 2026 with an RTX 3070 Laptop GPU (8 GB VRAM).

## What changed

- Foreground evidence supplies positive points to SAM2 instead of cutting the final object by color. Dark ceramic and mug interiors are retained.
- Material-preserving alpha compositing replaces the live pipeline's Poisson color mixing. The original scene is preserved outside the placement region.
- Contact-shadow darkening comes from the generated image, bounded using estimated relative depth. This is an image-space approximation, not physically calibrated 3D rendering.
- Invalid object extraction stops with an actionable error instead of retrying the same deterministic failure repeatedly. Unexpected failures still have bounded retries.
- Cached model snapshots are resolved locally. Offline mode is enabled in this installation; initial model downloads still require internet.
- The CLI accepts `--seed` and `--steps`. Omitting a seed requests a new variation.

## Verification

Two real-model runs completed in containers started with `--network none`, using existing model weights:

| Working resolution | Steps | Seed | Pipeline time |
| --- | --- | --- | --- |
| 512 x 512 | 30 | 42 | 33.1 seconds |
| 768 x 768 | 30 | 42 | 39.9 seconds |

The original 1254 x 1254 image resolution was retained. Both output images were visually inspected. The 768 version is suitable for a project demonstration: complete ceramic body, intact rim, one handle with a visible opening, soft contact shadow, and no rectangular background patch. Some edge/detail imperfections remain at close inspection. This is not a guarantee that arbitrary objects, seeds, or input scenes will be equally realistic.

58 targeted API, workflow, core, worker, and compositing tests passed. The Windows lightweight environment does not have Torch or scikit-image; four service tests could not run successfully there and four were skipped. Real inference used the Docker environment containing those dependencies.

## Run on this computer

The end-to-end API run completed without retries (job `106751d6-bbf8-4d5f-b54b-0aead1af5d72`), with 33.778 seconds of pipeline processing. Its final file, `result-v6-verified-mug.png`, was visually inspected and is byte-identical to the offline 768-pixel test output. SHA-256: `66cf30b86b21d758113aa8f4516740fcb3825e4fbfb7312169b4cda32e629532`.

Docker Desktop must show its engine as running. The updated worker image is already installed locally. No model downloads or full rebuild are necessary on this computer.

```powershel
0-86l
cd C:\Users\banut\deepscene
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --no-build
python scripts\smoke_api.py --image photo.jpg --prompt "A red ceramic coffee mug standing upright on the wooden table, a single mug with one handle, photorealistic" --seed 42 --output result-mug-new.png
```

Choose a new output filename each time. To try another object, change the prompt and omit `--seed` for a new random variation. A detailed prompt should describe one object, its material, and where it rests. The default placement is the central/lower rectangle; use the API's placement coordinates for other locations.

Expect a PNG and a `.png.json` receipt. The receipt deliberately keeps `visual_quality_verified` false because the script cannot judge realism. Inspect every new output before presenting it.

Local settings now use `GENERATION_MAX_SIDE=768` and `MODEL_LOCAL_FILES_ONLY=true`. For a faster, softer preview, change the first value to 512 and recreate the worker with the compose command above. Changing resolution changes the result even with the same seed.

The pipeline does not guarantee semantic accuracy, realistic geometry for every object, or measured physical depth/lighting. Source-depth ControlNet remains optional because forcing an empty table's depth can suppress a newly requested object. The frontend is not included in this verification milestone.
