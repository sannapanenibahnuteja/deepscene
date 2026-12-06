# DeepScene Studio 2 — 24 November 2026

**Current rendering update:** [Version 9 apple/shadow correction](REALISM_FIX_V9.md).
New requests use guidance 5. The original v8 measurements below used guidance 7
and are retained as historical results; the EXE itself remains compatible.

The new executable is `C:\Users\banut\deepscene\dist\DeepScene-Studio-2.exe`.
It bundles the native frontend and Python runtime. Docker Desktop, the project
folder, installed backend images and cached AI model volumes are still required.
Copying the EXE alone to another computer is not a complete installation.

## Run on this computer

1. Start Docker Desktop and wait for its engine.
2. Open **DeepScene-Studio-2.exe** (the old DeepScene.exe is the older release).
3. Click **Start backend**, then **Local account** and sign in. Create a local
   account if needed; use a password of at least 12 characters. No email is sent.
4. **Open scene**, choose a PNG/JPEG/WebP photo, and draw a rectangle large enough
   for the whole object. Put the bottom of the rectangle on its supporting surface.
5. Keep **Fine detail**, describe one object or connected arrangement, and generate.
6. Inspect the shape, contact shadow and placement; use **Compare original**.
   **Save image** writes a PNG plus a JSON record. Save before closing.

No restart is needed between generations. Leave Seed blank for a variation. A
fixed seed is reproducible only with matching input, placement, settings and runtime.
Use **Cancel current job** to stop a job before submitting another. It removes
that job's server artifacts, while preserving your original file. Closing the app
alone leaves the backend running. A failed foreground check is not automatically
retried endlessly: change the seed, rectangle or prompt before trying again.

## Reproduce a checked example

Open `photo.jpg` in the project folder. Use **Reset placement**, **Fine detail**,
Seed **42**, and this exact prompt:

> A red ceramic coffee mug standing upright on the wooden table, a single mug with one handle, photorealistic

Command-line equivalent (choose a new filename each time):

```powershell
cd C:\Users\banut\deepscene
python scripts\smoke_api.py --image photo.jpg --prompt "A red ceramic coffee mug standing upright on the wooden table, a single mug with one handle, photorealistic" --quality detail --sampler dpmpp_2m --steps 28 --seed 42 --output studio2-mug.png
```

## What changed

- Context crops enlarge small edit regions for diffusion while retaining nearby
  scene context; the final image keeps its original dimensions.
- Foreground selection considers both point-guided and box-only SAM2 proposals.
  It favors complete connected objects, rejects scattered reflection fragments,
  broad background masks and candidates with too little actual change.
- Material colors and dark object parts survive compositing. Shadows fade before
  the rectangle edge, reducing pasted rectangular patches.
- Depth Anything V2 supplies relative inverse depth for foreground occlusion and
  limiting contact-shadow placement. This is an estimate, not a measured 3D scene.
- RealVisXL SDXL inpainting uses the photograph as context. DPM++ 2M Karras is used
  for Detail/Preview; Balanced preserves the checkpoint scheduler. Empty-scene
  depth ControlNet remains opt-in because it can suppress a newly requested object.
- Two recent scene analyses are cached in worker RAM. Repeated edits at the same
  image and resolution skip scene segmentation/depth. Models are unloaded between
  stages to fit the tested 8 GB GPU; cached analyses do not occupy GPU memory.
- Session expiry allows sign-in and resuming the current job. Saved PNGs include
  JSON settings/model metadata. Old results are cleared when submitting a new job.

The context-crop approach is consistent with the [Diffusers inpainting guidance](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inpaint).
The sampler configuration follows the [DPM-Solver documentation](https://huggingface.co/docs/diffusers/api/schedulers/multistep_dpm_solver).

## Verification and limits

Actual GPU inference used RTX 3070 Laptop, 8 GB VRAM, 32 GB system RAM, cached
weights, and Docker `--network none`. These are local measurements, not promises
for every photo or computer. Raw images and JSON receipts are retained in this
chat's `outputs/v8-final` and related benchmark directories.

| Test | Settings | Pipeline time | Inspection |
| --- | --- | --- | --- |
| Glass vase with white lilies | Detail, seed 2665112552, small selected region | 39.6 s | Full arrangement retained; usable demo, fine glass/petal edges remain imperfect |
| Red ceramic mug | Detail, seed 42, default placement, cached scene analysis | 33.3 s | Complete body, rim and handle, local contact shadow; usable demo |
| Installed backend end-to-end mug | Detail, seed 42, fresh analysis | 44.8 s | API/queue/GPU/download completed; visually checked; pixels outside placement exactly preserved |
| Red mug preview | 512, 20 steps, seed 42, fresh scene analysis | 34.0 s | Object present but visibly rougher; preview only |
| Open silver laptop | Detail, seed 43 | Rejected | Raw generation contained no laptop; foreground gate correctly refused output |

Earlier Balanced laptop testing retained only a keyboard and is a visual failure.
Neither a completed job nor the foreground gate certifies prompt accuracy or
photorealism. Transparent materials, tiny details, exact text/keyboards, hands,
multiple separate objects and difficult perspectives remain unreliable. The
pipeline does not perform semantic object verification or physically traced lighting.
It does not guarantee insertion of anything into any photograph.

Regression verification: 71 Windows API/worker/numeric/desktop tests passed
(one transient Tcl initialization error passed on targeted rerun), plus 31 AI
runtime service tests passed in a network-disabled Linux container. The tests
cover preservation outside edits, fragment rejection, model adapters, caching,
job behavior and desktop callbacks; image realism was assessed separately by
looking at the actual generated images.

The built EXE was launched, its native window inspected, and its Start backend
button reached Backend ready on the internet-isolated configuration. Frontend
callbacks were tested separately from the real API/GPU end-to-end run; no claim
is made that an automated user signed in through the packaged app.

Executable size: 18,584,002 bytes. SHA-256:
`255fe2fed1f1b94d4fbb7655a71b5fc1781554c0c0212b211f66dbacf28cd5bb`.

## Internet and setup

Generation works with or without the host being online; it always uses local
models. No paid cloud provider, API key or image-upload service is configured.
The desktop launcher uses the internet-isolated Compose network and refuses to
pull images or download models. Internet is only needed for a first installation
or model updates unless dependencies are transferred from another installation.
See [setup guide](SETUP_GUIDE.md) and [desktop requirements](DESKTOP.md).

The EXE is locally built and unsigned. It is a frontend launcher, not an installer
for the several-gigabyte AI runtime. Your installed backend has been upgraded;
the previous worker image remains available as `deepscene-worker:verified-v6`
and the previous API as `deepscene-api:pre-studio2`.
