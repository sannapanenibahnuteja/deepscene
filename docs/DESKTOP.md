# DeepScene for Windows

**Current frontend:** [Gallery Studio instructions and examples](GALLERY_STUDIO.md), executable `dist/DeepScene-Gallery-3.2.1.exe`. The Studio 2 steps below describe the previous interface; backend setup and offline requirements also apply to Gallery Studio.

See [Studio 2 verified results and changes](STUDIO_2.md) for the current release.

## Start in five steps

1. Open Docker Desktop and wait for **Engine running**.
2. Double-click `C:\Users\banut\deepscene\dist\DeepScene-Gallery-3.2.1.exe`.
3. Click **Start backend**. Wait for **Backend ready**. Startup can take a minute.
4. Click **Local account**, then **Create account** the first time. Use an email-shaped address and a password of at least 12 characters. No email is sent; the account exists only in your local database. Use **Sign in** on later launches. Passwords are not saved by the desktop app.
5. Click **Open scene**, choose a JPEG/PNG/WebP image, drag a rectangle where the object belongs, enter a prompt, and click **Generate scene**. Compare with the original, then **Save image**.

Try one object at a time: `A red ceramic coffee mug standing upright on the wooden table, photorealistic`. Multiple objects are not reliably retained by the current foreground extractor. A job reaching 100% does not certify semantic accuracy or realism.

Leave Seed blank for a new variation; enter 42 to reproduce a run with the same settings and runtime. Placement and resolution also affect results. Fine detail is the default (1024, 28 steps); Balanced uses 768 and 30 steps; Fast preview uses 512 and 20 steps. Smaller previews may have rough edges. These are ordinary diffusion steps, not a distilled fast model. Save image writes a PNG and a JSON receipt with the settings and model metadata.

**Cancel current job** removes only that unfinished job and its server-side artifacts, not your original input file. Cancellation is cooperative: a model operation can take a moment to stop. Closing the desktop window does not stop Docker or cancel a job; cancel first if desired. Save completed results before closing because the app does not yet provide persistent history.

## What “offline” means

The native frontend contains no browser pages, remote fonts, analytics, or cloud APIs. It sends images only to `127.0.0.1:8000`, ignoring system HTTP proxies. The launcher uses the offline Compose override, which puts the AI worker and supporting services on an **internal Docker network with no external route** and sets `MODEL_LOCAL_FILES_ONLY=true`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and disabled Hugging Face telemetry. The API additionally joins a bridge so Docker Desktop can expose its loopback port; it uses local storage, local authentication, and no cloud image services. Startup uses `--no-build --pull never` so it cannot pull Docker images.

The frontend/backend communicate over the computer's loopback/local Docker network. That is local networking, not an internet connection. Docker Desktop itself is separate software and may perform its own update/account checks; the app does not change Docker's global settings.

## Requirements and portability

This executable bundles the **desktop frontend and Python runtime**, not the multi-gigabyte AI models, Docker engine, database, or NVIDIA driver. On this computer those backend dependencies are already installed. Keep the configured `deepscene` project folder and Docker volumes. Do not delete volumes or factory-reset Docker.

Copying only the EXE to a new computer is not enough. That computer needs Docker Desktop/WSL2, compatible NVIDIA drivers/GPU for this GPU launcher, the configured project, the same backend Docker images, and the model cache and data volumes. These can be transferred from an existing installation for offline setup; otherwise the first setup/download requires internet. Never distribute `.env`, private input images, database volumes, or credentials as part of a public package. CPU-only launch is not configured in this desktop version.

The EXE is locally built and unsigned. It is not a signed installer or a cloud service. No Python installation is needed to run the frontend EXE.

## Troubleshooting

- **Cannot start backend:** check Docker's engine, project folder, `.env`, cached images, and GPU setup. The launcher deliberately refuses to download missing dependencies.
- **Missing model:** supply the required cached model files during setup. Offline generation will fail rather than contact Hugging Face.
- **Account not found:** accounts created by earlier smoke tests used random credentials. Create your own local account in the app.
- **Wrong object:** use one concrete object and adjust the rectangle or seed. Inspect the final image yourself.
- **Network interrupted:** leave the app open while it retries polling. Do not submit duplicates.
- **Stop all services:** in PowerShell, run `docker compose -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.offline.yml stop` from the project folder. This preserves the model cache and data.

## Rebuild from source (developer only)

Use Python 3.12 on Windows. Install `desktop/requirements-build.txt` in a virtual environment, then run `./scripts/build_desktop.ps1` in PowerShell. Dependency installation may require internet; building does not download the AI models. The current result is `dist/DeepScene-Gallery-3.2.1.exe`.

## Gallery 3.2 additions

Full scene now uses a dedicated RealVisXL V5 checkpoint (Fine detail: 50+ steps). The older 28-step setting above applies to object insertion. BLIP photo captioning and explicit compatibility cautions run locally before queuing. OWL-ViT checks supported viewer-left/right instructions after full-scene generation. See [the current guide](SCENE_CONTEXT.md).
