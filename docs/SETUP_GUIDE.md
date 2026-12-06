# DeepScene setup guide

DeepScene runs image generation in a local worker and provides a Windows desktop
frontend plus an interactive API at http://localhost:8000/docs. Existing installations
can follow [Gallery Studio](GALLERY_STUDIO.md); new installations need the setup below.

Gallery Studio has three workflows: AI object insertion, full-scene AI generation
without an uploaded photo, and imported GLB object rendering with Blender Cycles.
The first two use Docker and cached models. The 3D workflow uses a separate local
Blender installation and does not need Docker or an account. See the gallery guide
for portable Blender setup, the included sample mug, and camera/light controls.

## Requirements

- Git, Python 3.12, and Docker Desktop with Docker Compose v2.
- On Windows, use Docker Desktop's Linux containers and WSL2 backend.
- For GPU inference, an NVIDIA GPU exposed to Docker and a driver compatible with
  the project's CUDA 12.8 PyTorch build. CPU mode is available but much slower.
- Internet for the initial dependency and model downloads, plus enough disk space
  for large Docker images and model weights. Memory needs depend on resolution.

With Docker, Python on the host only runs the environment bootstrap and client
scripts; you do not need to install the backend's Python dependencies on the host.

## First installation

Clone this repository from its GitHub Code menu, then open PowerShell in the cloned
`deepscene` folder. Verify the tools:

```powershell
git --version
python --version
docker version
docker compose version
```

Start Docker Desktop before continuing. Create the local configuration:

```powershell
python scripts\bootstrap_env.py
```

This creates `.env` with random application, database, and Redis secrets. Running
it again preserves the existing file. Do not commit `.env`. Keep these secrets
stable when restarting an existing database.

For NVIDIA GPU mode:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml ps
```

For CPU mode, use this instead:

```powershell
docker compose up -d --build
docker compose ps
```

Compose starts PostgreSQL, Redis, database migrations, the API, generation and
maintenance workers, and the scheduler. The migration container normally exits
successfully; it does not need to remain running.

The first build downloads large dependencies. Populate the model cache explicitly
while connected, before using the offline launcher:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 worker python scripts/download_models.py --download
```

Then launch the internet-isolated configuration:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.offline.yml up -d --no-build --pull never --force-recreate
```

Missing model files produce an actionable error. Normal generation does not
silently download weights. Build the Windows EXE using the instructions in
[Desktop](DESKTOP.md), or use an already-built EXE with this configured backend.

## Check the installation

```powershell
Invoke-RestMethod http://localhost:8000/health
docker compose logs --tail=100 api worker dispatcher migrate
```

The health response should report `healthy`, with database and Redis `ok`.
This confirms API dependencies; it does not prove that GPU inference works.

Supply your own `photo.jpg` in the project folder, then run:

```powershell
python scripts\smoke_api.py --image photo.jpg --prompt "A small blue ceramic coffee mug with a handle standing on the table, photorealistic" --output result-mug-01.png
```

The script uploads the photo, submits a real job, waits, and saves the PNG plus a
JSON receipt. See the [user manual](USER_MANUAL.md) for prompts and placement.
Personal input photos, generated outputs, model files, and `.env` are not included
in the repository. Docker images and cached model volumes are not part of Git.

## Everyday startup and shutdown

If the containers are already running, submit another job directly. No rebuild
or restart is required between prompts.

After restarting the computer, start Docker Desktop and run this in the project
folder for the GPU installation:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --no-build
```

For CPU mode, use `docker compose up -d --no-build`.

To stop GPU services while preserving saved data and model caches:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
```

Do not add `-v` unless you intend to delete persistent volumes, including the
database and cached models. Back up the database and storage together.

After pulling source changes, rebuild the selected configuration:

```powershell
git pull --ff-only
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

## Configuration

Edit `.env`, then recreate affected services with `docker compose ... up -d`
using the same Compose files as startup. Key settings:

| Setting | Purpose |
| --- | --- |
| `GENERATION_MAX_SIDE` | Working image resolution; try 512 to reduce memory demand. The final image returns to the original dimensions. |
| `ENABLE_CPU_OFFLOAD` | Reduce GPU memory use by moving model components to CPU. |
| `MODEL_LOCAL_FILES_ONLY` | Defaults to true; normal inference uses cached files only. |
| `HF_TOKEN` | Optional token for a replacement checkpoint requiring authentication. |
| `INPAINT_MODEL_ID`, `INPAINT_VARIANT` | SDXL inpainting model and checkpoint filename variant; see README before changing. |

The checked-in example uses a maximum working side of 1024. Studio 2 offers
512/768/1024 profiles bounded by this setting. Its tested Fine detail preset uses
1024, 28 steps and DPM++ 2M Karras. Higher resolution uses more resources.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `docker` is not recognized | Open a new PowerShell after installing Docker Desktop. Check its installation/PATH. |
| Cannot connect to Docker | Start Docker Desktop and wait until its engine is ready. |
| Cannot reach localhost:8000 | Run `docker compose ps` and inspect `api` and `migrate` logs. |
| Job stays queued | Inspect `worker`, `dispatcher`, and `beat` logs; all are needed. |
| CUDA out of memory | Set `GENERATION_MAX_SIDE=512`, keep CPU offload enabled, and recreate the worker. Avoid simultaneous GPU workloads. |
| Dependency/model download fails | Restore internet access and rerun the build or request. Cached downloads may be reused. |
| Old worker/defaults warning | Rebuild API and worker using the same CPU/GPU Compose configuration. |
| Missing Torch or scikit-image during local tests | Install the full developer requirements in a Python 3.12 environment, as described in README. |

For native Python development and automated tests, see [README](../README.md).
For the checks actually performed and remaining limitations, see
[verification record](../VERIFICATION.md).
