# Desktop verification — 15 October 2026

- Built `dist/DeepScene.exe` using PyInstaller 6.22.3, Python 3.12, Tk, and Pillow. The executable contains the native frontend, not Docker or model weights.
- SHA-256: `8bb54ab4e4d8ff5b9e751ca93ab4601d526fb462762628153a5db1725c258df6`.
- Opened the packaged executable and inspected the window. Adjusted process DPI handling and spacing so the save/cancel controls remain visible on the test display.
- Five native callback/transport unit tests passed: initial disabled state, submit/poll/preview/save/compare, cancellation targeting, download-free startup options, and localhost request targeting. These tests mock model results and do not certify generation quality.
- A separate real-model run used the desktop's actual API client against the isolated backend: job `d8c3f5e3-b2b5-4e96-93d2-87fc9ef4133d`, pipeline version 6, 768-pixel working resolution, 30 steps, seed 42, 35.939 seconds. Output was visually inspected: intact red mug with handle opening and contact shadow, no rectangular patch.
- Docker's `deepscene_offline` network reports `Internal=true`. The AI worker's external TCP connection attempt to `1.1.1.1:443` returned code 101 (network unreachable). Its `MODEL_LOCAL_FILES_ONLY` value is true. The API retains a separate bridge to expose `127.0.0.1:8000` on Docker Desktop.
- This validates a local/offline example, not arbitrary prompt accuracy. The user's laptop-and-mouse output contained only a mouse; multi-object requests remain unreliable.
- The executable is unsigned. No credentials, `.env`, model weights, input photos, or database are embedded in it.

See `DESKTOP.md` for usage, requirements, offline behavior, and portability limits.
