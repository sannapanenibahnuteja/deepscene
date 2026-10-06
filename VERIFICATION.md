# Verification record

## Update: 2026-10-06

Live Docker GPU jobs completed through the HTTP API, PostgreSQL, Redis, and Celery
for a red vase and blue mug. The latest mug run used object-mask selection version
5 and preserved every source pixel outside the placement rectangle. The result
hash matched its downloaded JSON receipt. API health reported database and Redis
healthy. These checks establish functional generation, not universal visual quality:
the mug retained interior/edge artifacts and a three-book prompt rendered poorly.

Seven focused mask/shadow/cancellation tests passed after the latest changes.
The broader local suite before the last non-vessel regression test had 77 passes,
4 skips, and 4 failures caused by missing Torch and scikit-image in that test
environment. The worker contains the model dependencies and ran actual inference.
A complete current-suite pass is not claimed.

A full worker rebuild encountered a dependency-download failure. The running
worker was updated using a small source-code layer on its existing dependency
image. A clean fresh-machine build of this exact revision remains unverified.

The following sections retain the historical verification record and its limits
as of September 22; the live Docker/GPU checks above supersede those historical
"not executed" entries.

## Historical record: 2026-09-22

Verified on 2026-09-22 with Python 3.12.10 on Windows and the pinned application,
computer-vision and ML dependencies. PyTorch in the test environment is
`2.8.0+cpu`; torchvision is `0.23.0+cpu`.

## Executed checks

- 81 automated tests pass, with no skipped tests or failures.
- Ruff passes across the codebase.
- `pip check` reports no broken requirements.
- Python compilation succeeds for application, migrations, scripts and tests.
- Alembic upgrade, ORM-schema comparison, and downgrade pass against a temporary
  SQLite database with foreign-key checks enabled in application tests.
- Alembic generates PostgreSQL migration SQL successfully for all five tables.
- OpenAPI exposes all nine requested operations. Importing the API does not import
  PyTorch or download models.
- Main and GPU Compose files parse as YAML and have consistent service/queue wiring.
- Installed SAM2/Diffusers API signatures match the implementation. Actual SAM2
  image preprocessing and mask postprocessing run in adapter tests.

Tests exercise real password hashing, JWT validation, HTTP validation, image
decoding, metadata stripping, file storage, SQL transactions, cross-user access
restrictions, cancellation, recovery, bounded retries and duplicate job delivery.
The HTTP-to-worker integration test uploads an image, queues it, executes worker
logic, polls, downloads the output and deletes all stored artifacts.

Numeric tests execute actual NumPy, OpenCV, Pillow, scikit-image and PyTorch code
for depth normalization, cue fusion, foreground protection, illumination, shadows,
color transfer, Poisson blending, edge smoothing and preservation of unedited
pixels. Model-only boundaries and external Redis publication are replaced inside
tests; those replacements are not used by production code.

Two third-party deprecation warnings occur in Starlette's test client: its httpx
adapter and an AnyIO BlockingPortal alias. They do not cause test failures.

## Fixed during verification

- Explicitly select the RealVisXL `fp16` checkpoint filename variant. The upstream
  repository does not provide the unqualified U-Net weight filename.
- Select the available `fp16` depth ControlNet variant while using float32 CPU
  compute; variants and compute dtype are independent.
- Treat an empty optional Hugging Face token as anonymous access.
- Verify actual SAM2 point/box processor shapes and selected-mask resizing.
- Ensure registration flushes the new user before inserting its audit foreign key.
- Bound incoming request bytes before multipart parsing can spool unlimited data.
- Remove complete job directories, including metadata, on safe deletion.
- Publish generated seed metadata through the authenticated job-details response.

## Not executed in this environment

- Docker image builds and live Compose startup: Docker was not available in the
  session. YAML parsing is not a substitute for a Docker build/runtime test.
- Real PostgreSQL/Redis/Celery multi-process integration: tests use SQLite and
  controlled transport boundaries. PostgreSQL SQL generation was checked but the
  migration was not applied to a live PostgreSQL server here.
- Full SAM2, Depth Anything V2, ControlNet and RealVisXL weight loading/generation:
  model weights were not downloaded. Neural adapter tests do not establish output
  quality or GPU memory sufficiency.
- CUDA inference: the host reports an RTX 3070 Laptop GPU with 8192 MiB VRAM, but
  the isolated test environment contains CPU PyTorch. The provided CUDA Docker
  override and actual model execution still need a deployment smoke test.

## Deployment verification commands

From the extracted repository, with Docker installed:

```sh
python scripts/bootstrap_env.py
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose ps
docker compose logs --tail=100 api worker dispatcher migrate
python scripts/smoke_api.py --image photo.jpg --prompt "A small red ceramic vase standing on the table" --output result.png
```

Supply an actual local `photo.jpg`. The smoke command runs real queued inference,
downloads the generated image, and reports failures. Inspect that output on the
intended image domain before treating the deployment as production-validated.
