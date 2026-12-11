"""Exercise registration, upload, real queued inference, polling and PNG download."""

import argparse
import io
import hashlib
import json
import mimetypes
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--mode", choices=["insert", "full_scene"], default="insert")
    parser.add_argument("--size", choices=["1024x768", "1024x1024", "768x1024"], default="1024x768", help="New canvas dimensions for full_scene mode")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--email", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--output", type=Path, default=Path("result.png"))
    parser.add_argument("--timeout", type=int, default=10800)
    parser.add_argument("--seed", type=int, default=None, help="Use a fixed seed to reproduce a result; omitted means a new variation")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--quality", choices=["draft", "balanced", "detail"], default="detail")
    parser.add_argument("--sampler", choices=["checkpoint", "dpmpp_2m"], default="dpmpp_2m")
    args = parser.parse_args()
    if args.mode == "insert" and args.image is None:
        parser.error("--image is required for insertion; use --mode full_scene to generate without a photo")
    if args.output.suffix.lower() != ".png":
        parser.error("Output filename must end in .png (for example result-laptop.png).")
    if args.output.exists():
        parser.error("Output already exists. Choose a new filename so an old image cannot be mistaken for this run.")
    token = None

    def request(path: str, data=None, content_type="application/json"):
        headers = {"Content-Type": content_type}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = json.dumps(data).encode() if isinstance(data, dict) else data
        req = urllib.request.Request(args.url.rstrip("/") + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                raw = response.read()
                return json.loads(raw) if "json" in response.headers.get("Content-Type", "") else raw
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"Cannot reach {args.url}: {exc.reason}") from exc

    schema = request("/openapi.json")["components"]["schemas"]["GenerateRequest"]["properties"]
    if args.mode == "full_scene" and "full_scene" not in schema.get("mode", {}).get("enum", []):
        raise SystemExit("The running API does not support full scenes yet. Rebuild and restart api and worker.")
    expected = {"strength": 1.0, "controlnet_conditioning_scale": 0.0, "color_method": "none"}
    if any(schema.get(key, {}).get("default") != value for key, value in expected.items()):
        raise SystemExit("The running API has outdated insertion defaults. Rebuild and restart api and worker before generating.")

    email = args.email or f"smoke-{secrets.token_hex(5)}@example.com"
    password = args.password or secrets.token_urlsafe(24)
    if not args.email:
        request("/auth/register", {"email": email, "password": password})
    elif not args.password:
        parser.error("--email requires --password for an existing account")
    token = request(
        "/auth/login", urllib.parse.urlencode({"username": email, "password": password}).encode(),
        "application/x-www-form-urlencoded",
    )["access_token"]
    boundary = secrets.token_hex(20)
    if args.mode == "full_scene":
        canvas = Image.new("RGB", tuple(map(int, args.size.split("x"))), (128, 128, 128))
        buffer = io.BytesIO()
        canvas.save(buffer, "PNG")
        image_data, suffix, mime = buffer.getvalue(), ".png", "image/png"
    else:
        image_data = args.image.read_bytes()
        suffix = args.image.suffix.lower()
        mime = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input{suffix}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode() + image_data + f"\r\n--{boundary}--\r\n".encode()
    uploaded = request("/image/upload", body, f"multipart/form-data; boundary={boundary}")
    job_id = uploaded["job_id"]
    print(f"Job: {job_id}", flush=True)
    request("/image/generate", {"job_id": job_id, "mode": args.mode, "prompt": args.prompt, "seed": args.seed, "steps": args.steps, "quality": args.quality, "sampler": args.sampler, "guidance_scale": args.guidance_scale})
    deadline = time.monotonic() + args.timeout
    previous = None
    while time.monotonic() < deadline:
        status = request(f"/jobs/{job_id}/status")
        current = (status["status"], status["stage"], status["progress"])
        if current != previous:
            print(f"{current[0]}: {current[1]} ({current[2]}%)", flush=True)
            previous = current
        if status["status"] == "completed":
            details = request(f"/jobs/{job_id}")
            metadata = details.get("result_metadata") or {}
            if (args.mode == "insert" and metadata.get("object_mask_selection_version", 0) < 8) or (args.mode == "full_scene" and metadata.get("mode") != "full_scene"):
                raise SystemExit(f"Job {job_id} used an outdated worker. Rebuild and restart worker; output was not accepted.")
            image_bytes = request(f"/jobs/{job_id}/result")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(image_bytes)
            receipt = args.output.with_suffix(args.output.suffix + ".json")
            receipt.write_text(json.dumps({
                "job_id": job_id,
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "params": details["params"],
                "metadata": metadata,
                "visual_quality_verified": False,
            }, indent=2), encoding="utf-8")
            print(f"Saved {args.output.resolve()}")
            print(f"Run details: {receipt.resolve()}; visual inspection is still required.")
            return
        if status["status"] in {"failed", "cancelled"}:
            raise SystemExit(status["error"] or status["status"])
        time.sleep(5)
    raise SystemExit(f"Polling timeout; job {job_id} remains available through the API")


if __name__ == "__main__":
    main()
