"""Contract and authorization tests using actual auth, decoded images, SQL, and files."""

import io
from uuid import uuid4

import pytest
from fastapi import HTTPException
from PIL import Image as PILImage
from PIL.PngImagePlugin import PngInfo
from sqlalchemy import func, select

from app.core.database import utcnow
from app.models import AuditLog, Image, Job, Output, User


def image_bytes(size=(64, 48), mode="RGB", format="PNG", **kwargs) -> bytes:
    stream = io.BytesIO()
    PILImage.new(mode, size, (60, 120, 180, 0) if mode == "RGBA" else (60, 120, 180)).save(stream, format=format, **kwargs)
    return stream.getvalue()


def upload(client, auth_headers, data=None, filename="room.png") -> dict:
    response = client.post("/image/upload", headers=auth_headers, files={"file": (filename, data or image_bytes(), "image/png")})
    assert response.status_code == 201, response.text
    return response.json()


def test_register_hashes_password_and_audits(client, db):
    response = client.post("/auth/register", json={"email": "Editor@Example.com", "password": "Correct horse 482!"})
    assert response.status_code == 201
    assert response.json()["email"] == "editor@example.com"
    user = db.get(User, response.json()["id"])
    assert user.password_hash != "Correct horse 482!"
    assert "password" not in response.json()
    assert db.scalar(select(AuditLog).where(AuditLog.user_id == user.id)).event == "user.registered"
    duplicate = client.post("/auth/register", json={"email": "EDITOR@example.com", "password": "Correct horse 482!"})
    assert duplicate.status_code == 409
    assert db.scalar(select(func.count()).select_from(User)) == 1


def test_password_validation_and_extra_fields(client):
    assert client.post("/auth/register", json={"email": "bad", "password": "tiny"}).status_code == 422
    assert client.post("/auth/register", json={"email": "user@example.com", "password": "long enough password", "is_active": True}).status_code == 422


def test_login_and_token_errors(client, registered, auth_headers, db):
    assert client.post("/auth/login", data={"username": registered["email"], "password": "incorrect"}).status_code == 401
    assert client.post("/auth/login", data={"username": "missing@example.com", "password": "incorrect"}).status_code == 401
    assert client.get(f"/jobs/{uuid4()}").status_code == 401
    assert client.get(f"/jobs/{uuid4()}", headers={"Authorization": "Bearer invalid.jwt"}).status_code == 401
    user = db.get(User, registered["id"])
    user.is_active = False
    db.commit()
    assert client.get(f"/jobs/{uuid4()}", headers=auth_headers).status_code == 401
    assert client.post("/auth/login", data={"username": registered["email"], "password": "Correct horse 482!"}).status_code == 401


def test_upload_normalizes_metadata_alpha_and_creates_draft(client, auth_headers, db, storage, queued_jobs):
    metadata = PngInfo()
    metadata.add_text("private", "remove me")
    uploaded = upload(client, auth_headers, image_bytes(mode="RGBA", pnginfo=metadata), filename="../../room.png")
    assert uploaded["status"] == "awaiting_input"
    assert (uploaded["width"], uploaded["height"]) == (64, 48)
    job = db.get(Job, uploaded["job_id"])
    source = db.get(Image, uploaded["image_id"])
    assert job.status == "awaiting_input" and not queued_jobs
    assert source.original_filename == "room.png"
    with PILImage.open(storage.resolve(source.storage_key)) as normalized:
        assert normalized.mode == "RGB"
        assert not normalized.info
        assert normalized.getpixel((0, 0)) == (255, 255, 255)
    assert len(source.sha256) == 64


def test_upload_applies_exif_orientation(client, auth_headers):
    exif = PILImage.Exif()
    exif[274] = 6
    uploaded = upload(client, auth_headers, image_bytes(size=(64, 48), format="JPEG", exif=exif))
    assert (uploaded["width"], uploaded["height"]) == (48, 64)


@pytest.mark.parametrize("data,expected", [(b"", 422), (b"not an image", 422), (image_bytes(format="BMP"), 415), (image_bytes(size=(513, 64)), 413)], ids=["empty", "invalid", "unsupported", "oversized"])
def test_upload_rejects_invalid_and_oversized_images(client, auth_headers, db, data, expected):
    response = client.post("/image/upload", headers=auth_headers, files={"file": ("image.png", data, "image/png")})
    assert response.status_code == expected
    assert db.scalar(select(func.count()).select_from(Job)) == 0


def test_upload_binary_limit_and_request_stream_limit(client, auth_headers):
    oversized = b"z" * (1024 * 1024 + 1)
    assert client.post("/image/upload", headers=auth_headers, files={"file": ("image.png", oversized, "image/png")}).status_code == 413
    oversized_request = b"z" * (3 * 1024 * 1024)
    assert client.post("/image/upload", headers=auth_headers, files={"file": ("image.png", oversized_request, "image/png")}).status_code == 413
    # A forged small length cannot bypass counting the actual ASGI request body.
    response = client.post("/image/upload", headers={**auth_headers, "Content-Length": "1"}, files={"file": ("image.png", oversized_request, "image/png")})
    assert response.status_code == 413


def test_generate_queues_once_and_exposes_progress(client, auth_headers, queued_jobs, db):
    uploaded = upload(client, auth_headers)
    payload = {"job_id": uploaded["job_id"], "prompt": "a red ceramic vase", "seed": 42}
    response = client.post("/image/generate", headers=auth_headers, json=payload)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"
    assert response.json()["params"]["seed"] == 42
    assert response.json()["result_metadata"] is None
    assert queued_jobs == [uploaded["job_id"]]
    assert db.get(Job, uploaded["job_id"]).queued_at is not None
    assert client.post("/image/generate", headers=auth_headers, json=payload).status_code == 409
    status = client.get(f"/jobs/{uploaded['job_id']}/status", headers=auth_headers)
    assert status.json()["stage"] == "queued"
    assert "params" not in status.json()
    assert client.get(f"/jobs/{uploaded['job_id']}/result", headers=auth_headers).status_code == 409
    assert client.get(f"/jobs/{uploaded['job_id']}", headers=auth_headers).json()["result_metadata"] is None


def test_broker_failure_keeps_durable_queued_job(client, auth_headers, db, monkeypatch):
    from app.api import routes

    uploaded = upload(client, auth_headers)

    def broken_broker(job_id):
        raise ConnectionError("broker down")

    monkeypatch.setattr(routes, "enqueue_job", broken_broker)
    response = client.post("/image/generate", headers=auth_headers, json={"job_id": uploaded["job_id"], "prompt": "a chair"})
    assert response.status_code == 202
    assert db.get(Job, uploaded["job_id"]).status == "queued"


def test_failed_job_can_retry_with_fresh_parameters(client, auth_headers, db):
    uploaded = upload(client, auth_headers)
    job = db.get(Job, uploaded["job_id"])
    job.status, job.stage, job.error, job.attempts = "failed", "failed", "Inference failed", 3
    job.completed_at = utcnow()
    db.commit()
    response = client.post("/image/generate", headers=auth_headers, json={"job_id": job.id, "prompt": "a small vase"})
    assert response.status_code == 202
    assert response.json()["error"] is None
    assert response.json()["completed_at"] is None
    assert response.json()["attempts"] == 0


@pytest.mark.parametrize("field,value", [
    ("prompt", " "), ("prompt", "x" * 2001), ("steps", 101), ("seed", -1), ("strength", 0),
    ("guidance_scale", 21), ("shadow_opacity", 0.9), ("color_method", "unknown"),
    ("placement", {"x": 0.9, "y": 0.1, "width": 0.2, "height": 0.2}),
    ("placement", {"x": 0, "y": 0, "width": 1, "height": 1}),
], ids=["blank-prompt", "long-prompt", "steps", "seed", "strength", "guidance", "opacity", "color", "outside", "area"])
def test_generation_validation(client, auth_headers, field, value):
    payload = {"job_id": str(uuid4()), "prompt": "a chair", field: value}
    assert client.post("/image/generate", headers=auth_headers, json=payload).status_code == 422


def test_all_job_operations_are_owner_scoped(client, auth_headers):
    uploaded = upload(client, auth_headers)
    client.post("/auth/register", json={"email": "second@example.com", "password": "Correct horse 927!"})
    token = client.post("/auth/login", data={"username": "second@example.com", "password": "Correct horse 927!"}).json()["access_token"]
    other = {"Authorization": f"Bearer {token}"}
    for suffix in ("", "/status", "/result"):
        assert client.get(f"/jobs/{uploaded['job_id']}{suffix}", headers=other).status_code == 404
    assert client.delete(f"/jobs/{uploaded['job_id']}", headers=other).status_code == 404
    assert client.post("/image/generate", headers=other, json={"job_id": uploaded["job_id"], "prompt": "a chair"}).status_code == 404
    assert client.get(f"/jobs/{uploaded['job_id']}", headers=auth_headers).status_code == 200


def test_delete_cancels_draft_and_removes_source(client, auth_headers, db, storage):
    uploaded = upload(client, auth_headers)
    source = db.get(Image, uploaded["image_id"])
    response = client.delete(f"/jobs/{uploaded['job_id']}", headers=auth_headers)
    assert response.status_code == 204 and response.content == b""
    db.expire_all()
    job = db.get(Job, uploaded["job_id"])
    assert job.status == "cancelled" and job.deleted_at is not None
    assert not storage.resolve(source.storage_key).exists()
    assert client.get(f"/jobs/{job.id}", headers=auth_headers).status_code == 404


def test_delete_running_job_preserves_inflight_source(client, auth_headers, db, storage):
    uploaded = upload(client, auth_headers)
    job = db.get(Job, uploaded["job_id"])
    job.status, job.stage, job.run_token = "running", "generation", str(uuid4())
    db.commit()
    assert client.delete(f"/jobs/{job.id}", headers=auth_headers).status_code == 204
    db.expire_all()
    assert db.get(Job, job.id).status == "cancelled"
    assert storage.resolve(db.get(Image, uploaded["image_id"]).storage_key).exists()


def test_completed_result_download_and_deletion(client, auth_headers, db, storage):
    uploaded = upload(client, auth_headers)
    job = db.get(Job, uploaded["job_id"])
    keys = {name: storage.new_key(job.user_id, job.id, f"result/{name}.png") for name in ("image", "segmentation", "depth", "lighting")}
    for key in keys.values():
        storage.save_image(PILImage.new("RGB", (64, 48), "red"), key)
    metadata_key = storage.new_key(job.user_id, job.id, "result/metadata.json")
    storage.save_json({"seed": 42}, metadata_key)
    db.add(Output(job_id=job.id, user_id=job.user_id, **{f"{name}_key": key for name, key in keys.items()}, metadata_json={"seed": 42}))
    job.status, job.stage, job.progress, job.completed_at = "completed", "completed", 100, utcnow()
    db.commit()
    result = client.get(f"/jobs/{job.id}/result", headers=auth_headers)
    assert result.status_code == 200 and result.headers["content-type"] == "image/png"
    assert PILImage.open(io.BytesIO(result.content)).getpixel((0, 0)) == (255, 0, 0)
    detail = client.get(f"/jobs/{job.id}", headers=auth_headers).json()
    assert detail["result_url"] == f"/jobs/{job.id}/result"
    assert detail["result_metadata"] == {"seed": 42}
    assert all(key not in detail for key in ("image_key", "storage_key", "depth_key"))
    assert client.delete(f"/jobs/{job.id}", headers=auth_headers).status_code == 204
    assert all(not storage.resolve(key).exists() for key in keys.values())
    assert not storage.resolve(metadata_key).exists()


def test_health_and_openapi(client, monkeypatch):
    from app.api import routes

    response = client.get("/health")
    assert response.json() == {"status": "healthy", "database": "ok", "redis": "ok"}

    def down():
        raise ConnectionError("offline")

    monkeypatch.setattr(routes, "ping_redis", down)
    response = client.get("/health")
    assert response.status_code == 503 and response.json()["redis"] == "unavailable"
    document = client.get("/openapi.json").json()
    assert "/image/generate" in document["paths"]
    assert document["components"]["securitySchemes"]["OAuth2PasswordBearer"]["flows"]["password"]["tokenUrl"] == "auth/login"
    assert "image/png" in document["paths"]["/jobs/{job_id}/result"]["get"]["responses"]["200"]["content"]


def test_rate_limit_failure_stops_authenticated_request(client, auth_headers, monkeypatch):
    from app.api import dependencies

    def reject(*args, **kwargs):
        raise HTTPException(status_code=429, detail="Too many requests", headers={"Retry-After": "60"})

    monkeypatch.setattr(dependencies, "enforce_rate_limit", reject)
    response = client.get(f"/jobs/{uuid4()}", headers=auth_headers)
    assert response.status_code == 429 and response.headers["retry-after"] == "60"
