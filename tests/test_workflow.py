"""HTTP-to-worker integration with neural inference replaced only at its boundary."""

import io
import pytest
from types import SimpleNamespace

from PIL import Image

from app.workers import tasks


@pytest.mark.parametrize("mode", ["insert", "full_scene"])
def test_upload_queue_worker_poll_download_and_delete(
    client, auth_headers, session_factory, storage, queued_jobs, monkeypatch, mode
):
    monkeypatch.setattr(tasks, "SessionLocal", session_factory)
    monkeypatch.setattr(tasks, "get_storage", lambda: storage)
    source = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(source, format="PNG")
    uploaded = client.post(
        "/image/upload",
        headers=auth_headers,
        files={"file": ("scene.png", source.getvalue(), "image/png")},
    )
    assert uploaded.status_code == 201
    job_id = uploaded.json()["job_id"]

    class TestNeuralBoundary:
        def run(self, image, params, progress):
            assert params["prompt"] == "a blue cube"
            assert params["seed"] == 42
            assert params["mode"] == mode
            progress("generation", 70)
            return SimpleNamespace(
                image=Image.new("RGB", image.size, "blue"),
                segmentation=Image.new("L", image.size, 128),
                depth=Image.new("I;16", image.size, 32768),
                lighting=Image.new("RGB", image.size, "white"),
                metadata={"seed": 42},
            )

    monkeypatch.setattr(tasks, "_get_pipeline", TestNeuralBoundary)
    queued = client.post(
        "/image/generate",
        headers=auth_headers,
        json={"job_id": job_id, "prompt": "a blue cube", "seed": 42, "mode": mode},
    )
    assert queued.status_code == 202
    assert queued_jobs == [job_id]
    tasks.process_job.run(queued_jobs[0])
    result = client.get(f"/jobs/{job_id}", headers=auth_headers)
    assert result.json()["status"] == "completed"
    assert result.json()["result_metadata"]["seed"] == 42
    downloaded = client.get(f"/jobs/{job_id}/result", headers=auth_headers)
    assert downloaded.status_code == 200
    with Image.open(io.BytesIO(downloaded.content)) as final:
        assert final.size == (64, 64)
        assert final.getpixel((32, 32)) == (0, 0, 255)
    assert client.delete(f"/jobs/{job_id}", headers=auth_headers).status_code == 204
    assert client.get(f"/jobs/{job_id}/result", headers=auth_headers).status_code == 404
    assert not list(storage.root.rglob("*.png"))
    assert not list(storage.root.rglob("metadata.json"))
