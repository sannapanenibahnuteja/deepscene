# DeepScene

Python 3.12 backend for context-aware object insertion: FastAPI, PostgreSQL, Redis,
Celery, SAM2, Depth Anything V2, SDXL depth ControlNet, and RealVisXL inpainting.
The production inference path uses real model weights; it has no synthetic mode.

Windows users: [Gallery Studio quick start and controls](docs/GALLERY_STUDIO.md).
The native frontend is built as `dist/DeepScene-Gallery-3.2.1.exe`; it uses the local
Docker backend and cached models. It is not a standalone model installer.

Gallery Studio includes object insertion, **Full scene** generation from a prompt
without a photo, and a separate **3D render** mode for imported GLB objects using
local Blender Cycles path tracing. See the gallery guide for setup and limitations.

Start with the [setup guide](docs/SETUP_GUIDE.md), then follow the
[user manual](docs/USER_MANUAL.md) for prompts, placement, downloads, and troubleshooting.

## Docker startup

Install Docker Engine/Desktop with Compose v2. Run from this directory:

```sh
python scripts/bootstrap_env.py
docker compose up -d --build
docker compose logs -f worker
```

After changing pipeline code, rebuild and recreate the API and workers before
submitting another job; an already-running worker keeps the previous code:

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build --force-recreate
docker compose ps
```

Use the GPU Compose override only on an NVIDIA/WSL2-capable Docker installation.
For CPU-only use, omit `-f docker-compose.gpu.yml`; generation will be much slower.
Existing output images are immutable results, so generate a new filename after an
update rather than expecting an old `result.png` to change.

Compose starts PostgreSQL and Redis, applies the Alembic migration, then starts the
API, generation worker, maintenance worker and beat scheduler. Swagger is at
<http://localhost:8000/docs>, OpenAPI at <http://localhost:8000/openapi.json>, and
readiness at <http://localhost:8000/health>. Secrets are generated in an ignored
`.env`; rerunning bootstrap leaves that file unchanged. The API and database ports
bind to loopback. Persistent volumes store the database, Redis journal, images,
model cache and beat schedule.

The default Docker image uses CPU PyTorch. For an NVIDIA host with the NVIDIA
Container Toolkit and a CUDA 12.8-compatible driver:

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Use the same Compose file arguments for later GPU rebuilds and changes. Keep one
generation process per assigned GPU. `ENABLE_CPU_OFFLOAD=true` reduces GPU memory
pressure; the pipeline unloads scene models before diffusion and unloads diffusion
before segmenting the inserted object. CPU execution uses float32 and can take a
long time. Checkpoint downloads require internet access, considerable disk space,
and sufficient host RAM. Capacity and image quality must be measured on the target
hardware; this repository does not promise a fixed VRAM or latency threshold.

Optional model download before the first request:

```sh
docker compose run --rm worker python scripts/download_models.py
```

Set `MODEL_LOCAL_FILES_ONLY=true` after caching for offline inference. Set `HF_TOKEN`
only if your chosen replacement model requires it. Review each checkpoint's model
card/license before deployment. The default SDXL inpainting checkpoint is
`OzzyGT/RealVisXL_V4.0_inpainting`; another **nine-channel SDXL inpainting** checkpoint,
including `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, can be configured through
`INPAINT_MODEL_ID`. An ordinary four-channel SDXL text-to-image checkpoint is rejected.
The default RealVisXL repository publishes `fp16` filenames, so `INPAINT_VARIANT=fp16`
is required. `CONTROLNET_VARIANT=fp16` also avoids downloading the larger full-precision
ControlNet file. Variants select checkpoint filenames; CPU execution still casts
weights to float32. Set a variant to an empty value when substituting a repository
that only provides unqualified weight filenames.

## Local installation

Use Python 3.12. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python scripts/bootstrap_env.py
docker compose up -d postgres redis
alembic upgrade head
```

On Linux/macOS, activate with `source .venv/bin/activate`; the remaining commands are
the same. For NVIDIA local inference use the PyTorch `cu128` wheel index instead of
`cpu`, subject to the host driver. Install `requirements.txt` without dev packages
when tests/linting are not needed.

Start these processes in separate terminals from the repository, with the virtual
environment activated:

```sh
celery -A app.workers.celery_app:celery_app worker --loglevel=INFO --pool=prefork --concurrency=1 -Q generation
celery -A app.workers.celery_app:celery_app worker --loglevel=INFO --pool=prefork --concurrency=1 -Q maintenance
celery -A app.workers.celery_app:celery_app beat --loglevel=INFO
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Native Windows Celery development uses `--pool=solo` in place of `prefork`. Celery's
process time limits are not enforced by the solo pool; the database lease still
expires at the absolute deadline and fences stale publication. Use Linux containers
for deployment and for enforceable worker time limits. The maintenance worker must
run separately so long inference does not block recovery.

## API workflow

All image and job endpoints require `Authorization: Bearer <access_token>`.

| Method | Path | Input / behavior |
| --- | --- | --- |
| POST | `/auth/register` | JSON email and 12–128 character password; returns account |
| POST | `/auth/login` | OAuth2 form `username=email`, `password`; returns JWT |
| POST | `/image/upload` | Multipart field `file`; returns image ID and draft job ID |
| POST | `/image/generate` | JSON below; queues the draft or retries a failed job |
| GET | `/jobs/{job_id}` | Parameters, progress, result URL and completed metadata |
| GET | `/jobs/{job_id}/status` | Compact progress response |
| GET | `/jobs/{job_id}/result` | Authenticated PNG download; 409 until completed |
| DELETE | `/jobs/{job_id}` | Hides the job, cancels work, removes stored artifacts |
| GET | `/health` | PostgreSQL and Redis readiness; 503 on failure |

Upload normalization applies EXIF orientation, strips metadata, flattens alpha onto
white, and stores RGB PNG. JPEG, PNG and still WebP are supported. Limits apply to
the streamed HTTP body, compressed image bytes, decoded pixel count and dimensions.
An upload creates `awaiting_input`; inference starts after submission of the prompt.

```json
{
  "job_id": "00000000-0000-0000-0000-000000000001",
  "prompt": "A small red ceramic vase standing on the table, photorealistic",
  "negative_prompt": "floating, distorted, text, watermark",
  "placement": {"x": 0.3, "y": 0.4, "width": 0.4, "height": 0.5},
  "guidance_scale": 7,
  "steps": 30,
  "seed": 42,
  "strength": 1.0,
  "shadow_opacity": 0.3,
  "shadow_blur": 12,
  "color_method": "none"
}
```

Use the actual job ID returned by upload. Placement coordinates are fractions of
image width/height; they specify the region in which the object may be inserted.
Negative prompts are optional. `color_method` supports `lab`, `histogram`, and `none`.
An omitted seed is sampled and recorded in `result_metadata`. Diffusers needs at
least one effective denoising step; very small steps/strength combinations increase
the scheduler step count accordingly and record both counts in result metadata.
Seeds support repeatability on a fixed software/hardware stack, not cross-device
bitwise equality.

Run the actual end-to-end workflow against a running deployment:

```sh
python scripts/smoke_api.py --image photo.jpg --prompt "A small red ceramic vase standing on the table" --output result.png
```

This creates a test account, uploads the supplied image, invokes the real queue and
models, polls, and downloads the result. Existing-account use supports `--email` and
`--password`. No externally hosted image is fetched automatically.

The object is not hard-coded. Change `--prompt` to request a different object and
choose a new `--output` filename for each run, for example:

```sh
python scripts/smoke_api.py --image photo.jpg --prompt "A small blue ceramic coffee mug with a handle standing on the table, photorealistic" --output result-blue-mug.png
```

Use a clear object, color, material, approximate size, and surface in the prompt.
The API accepts free-form object descriptions; it does not have a vase-only or
fixed-class list. The current foreground extractor is most reliable when a
distinct red, orange, yellow, green, blue, purple, violet, or pink object is
named. Color-free or low-contrast prompts use a generic fallback and may render
or segment poorly, so inspect each downloaded image before using it.

## Pipeline and operations

SAM2 samples a grid to estimate scene object masks. Depth Anything V2 estimates
normalized relative inverse depth; this is not metric geometry. LAB statistics and
Sobel gradients estimate ambient illumination and a dominant screen-space light
direction. Scene fusion produces `[1, 5, H, W]`: segmentation, depth, and three
illumination channels.

The pretrained depth ControlNet has **three conditioning channels**. The explicit
adapter repeats normalized depth into RGB. Segmentation controls protected regions
and occlusion; lighting drives color harmonization and postprocessing. Passing five
raw channels into this checkpoint would be invalid and is deliberately not done.
A learned joint five-channel ControlNet would require separate training and weights.

Diffusion inpaints the placement region. A second SAM2 pass estimates the inserted
object silhouette. When a prompt names a color, DeepScene uses that color to
isolate the object and rejects a result if the requested object cannot be found.
The color-guided path discards diffusion-painted shadows. DeepScene then makes a
small contact shadow at the object's base. This limits inpainted rectangular
patches and model-painted shadows, but cannot guarantee every prompt. Contact/directional shadows, bounded color matching,
Poisson blending and edge smoothing composite the result. The final image restores
the original resolution and preserves the background outside the edit/shadow region.
Lighting and shadow estimation are image-space approximations; monocular inputs
cannot guarantee physically correct scene reconstruction or every requested edit.
See [model/API references](docs/models.md) for checkpoint and upstream documentation.

PostgreSQL owns the durable job state. Redis notifications can be duplicated or lost
without losing the committed queued request: beat asks the maintenance worker to
redispatch stale queued rows and recover expired processing leases. A conditional
claim, renewable lease, absolute deadline and random run token protect every
progress/finalization write. Each attempt writes a separate directory. The worker
does not retain a database transaction while running models. Failures retry up to
`JOB_MAX_ATTEMPTS`; an explicit retry through the API starts a fresh attempt budget.

Deletion is cooperative during inference: a running model call may complete its
current stage before cancellation is observed. Stale workers cannot publish output.
Rows remain soft-deleted for audit history; source/output files are removed after
safe cancellation. Periodic recovery cleans expired cancelled attempts. A crash
during a filesystem write can leave an unreferenced file, so storage usage should
be monitored alongside database/volume backups.

JSON logs go to stdout. Passwords use Argon2; JWTs require issuer, audience, expiry
and token type. Auth and per-account limits share Redis and fail closed on Redis
outage. Storage paths remain private and are served through authenticated endpoints.
Configure explicit CORS origins and an HTTPS reverse proxy before external access.
Run the API behind the same request size limit at the proxy. Model runtime errors
returned to callers are sanitized. `/health` checks API dependencies, not model
readiness or GPU capacity; worker logs and the real smoke command cover those.

## Verification

```sh
python -m pytest -q
ruff check .
alembic check
```

Default tests exercise real HTTP/JWT/image/SQL/storage behavior, computer-vision
operations, queue recovery and migration upgrade/downgrade without downloading
checkpoints. External services and model calls are replaced only inside relevant
tests. `alembic check` requires a running, migrated database. See
[VERIFICATION.md](VERIFICATION.md) for what was actually executed when this package
was generated and what still requires deployment hardware.

## Shutdown

```sh
docker compose down
```

Named volumes survive shutdown. Back up PostgreSQL and the storage volume together.

## Scene generation and context advice

See [the scene and compatibility guide](docs/SCENE_CONTEXT.md) for the dedicated full-scene model, offline photo captioning, explainable compatibility cautions and viewer-left/right verification.
