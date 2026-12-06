"""Offline failure-path tests; production workers always use the real pipeline."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from billiard.exceptions import SoftTimeLimitExceeded
from PIL import Image as PILImage
from sqlalchemy import func, select, update

from app.core.database import utcnow
from app.models import AuditLog, Image, Job, Output, User
from app.workers import tasks


def test_invalid_foreground_fails_once_without_retry(worker, monkeypatch):
    from app.services.errors import InferenceInputError

    def fail(*args):
        raise InferenceInputError("No isolated inserted object was detected. Try another seed.")

    monkeypatch.setattr(tasks, "_get_pipeline", lambda: SimpleNamespace(run=fail))
    tasks.process_job.run(worker.job_id)
    job = read_job(worker)
    assert job.status == "failed"
    assert job.attempts == 1
    assert "another seed" in job.error


@pytest.fixture
def worker(session_factory, storage, monkeypatch):
    monkeypatch.setattr(tasks, "SessionLocal", session_factory)
    monkeypatch.setattr(tasks, "get_storage", lambda: storage)
    published = []

    def publish(*, args, task_id, retry):
        assert retry is False
        published.append((args[0], task_id))

    def unexpected_pipeline():
        raise AssertionError("This test did not configure its fake pipeline")

    monkeypatch.setattr(tasks.process_job, "apply_async", publish)
    monkeypatch.setattr(tasks, "_get_pipeline", unexpected_pipeline)
    user_id, job_id, image_id = (str(uuid4()) for _ in range(3))
    source_key = storage.new_key(user_id, job_id, "source.png")
    storage.save_image(PILImage.new("RGB", (24, 24), "white"), source_key)
    with session_factory() as db:
        db.add(User(id=user_id, email="worker@example.com", password_hash="test-only"))
        db.flush()
        db.add(Image(id=image_id, user_id=user_id, storage_key=source_key, original_filename="source.png", width=24, height=24, sha256="a" * 64))
        db.flush()
        db.add(Job(id=job_id, user_id=user_id, image_id=image_id, status="queued", stage="queued", queued_at=utcnow(), params={"prompt": "a vase"}))
        db.commit()
    return SimpleNamespace(db=session_factory, storage=storage, job_id=job_id, user_id=user_id, source_key=source_key, published=published)


def result_image():
    return SimpleNamespace(
        image=PILImage.new("RGB", (24, 24), "blue"),
        segmentation=PILImage.new("L", (24, 24), 128),
        depth=PILImage.new("L", (24, 24), 64),
        lighting=PILImage.new("RGB", (24, 24), "white"),
        metadata={"seed": 42, "model": "test-only"},
    )


def read_job(worker):
    with worker.db() as db:
        return db.get(Job, worker.job_id)


def mutate_job(worker, **values):
    with worker.db() as db:
        db.execute(update(Job).where(Job.id == worker.job_id).values(**values))
        db.commit()


def test_publication_failure_keeps_durable_job_and_recovery_retries(worker, monkeypatch, caplog):
    def broken_broker(**kwargs):
        raise ConnectionError("redis://private-password@example.invalid")

    monkeypatch.setattr(tasks.process_job, "apply_async", broken_broker)
    assert tasks.enqueue_job(worker.job_id) is False
    job = read_job(worker)
    assert job.status == "queued"
    assert job.attempts == 0
    assert job.task_id is None
    assert "private-password" not in caplog.text
    monkeypatch.setattr(tasks.process_job, "apply_async", lambda **kwargs: worker.published.append(kwargs))
    mutate_job(worker, queued_at=utcnow() - timedelta(minutes=10))
    assert tasks.recover_jobs.run()["published"] == 1
    assert len(worker.published) == 1
    assert read_job(worker).task_id is not None


def test_publish_reservation_expires_without_duplicate_publisher_storm(worker):
    assert tasks.enqueue_job(worker.job_id) is True
    assert tasks.enqueue_job(worker.job_id) is False
    assert len(worker.published) == 1
    first_id = read_job(worker).task_id
    mutate_job(worker, queued_at=utcnow() - timedelta(minutes=10))
    assert tasks.recover_jobs.run()["published"] == 1
    assert read_job(worker).task_id != first_id


def test_atomic_claim_accepts_only_one_concurrent_delivery(worker):
    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(tasks._claim_job, [worker.job_id, worker.job_id]))
    assert sum(claim is not None for claim in claims) == 1
    assert read_job(worker).attempts == 1


def test_success_duplicate_delivery_and_no_transaction_during_inference(worker, monkeypatch):
    invocations = []

    class Pipeline:
        def run(self, image, params, progress):
            assert worker.db.kw["bind"].pool.checkedout() == 0
            invocations.append(params)
            progress("segmentation", 20)
            progress("depth", 10)  # Progress is monotonic even with stale callbacks.
            assert read_job(worker).progress == 20
            return result_image()

    monkeypatch.setattr(tasks, "_get_pipeline", Pipeline)
    tasks.process_job.run(worker.job_id)
    tasks.process_job.run(worker.job_id)
    job = read_job(worker)
    assert job.status == "completed"
    assert job.progress == 100 and job.attempts == 1
    assert job.run_token is None and job.lease_expires_at is None
    assert len(invocations) == 1
    with worker.db() as db:
        output = db.scalar(select(Output).where(Output.job_id == job.id))
        assert db.scalar(select(func.count()).select_from(Output)) == 1
        assert output.metadata_json == {"seed": 42, "model": "test-only"}
        for key in (output.image_key, output.segmentation_key, output.depth_key, output.lighting_key):
            assert worker.storage.resolve(key).is_file()
        assert worker.storage.resolve(output.image_key).parent.name != job.id


def test_cancellation_during_inference_cleans_source_and_attempt(worker, monkeypatch):
    prefixes = []

    class Pipeline:
        def run(self, image, params, progress):
            job = read_job(worker)
            prefix = f"{worker.user_id}/{job.id}/{job.run_token}"
            prefixes.append(prefix)
            worker.storage.save_image(image, f"{prefix}/partial.png")
            mutate_job(worker, status="cancelled", deleted_at=utcnow())
            progress("generation", 50)
            raise AssertionError("Cancelled pipeline continued")

    monkeypatch.setattr(tasks, "_get_pipeline", Pipeline)
    tasks.process_job.run(worker.job_id)
    assert read_job(worker).status == "cancelled"
    assert not worker.storage.resolve(prefixes[0]).exists()
    assert not worker.storage.resolve(worker.source_key).exists()
    with worker.db() as db:
        assert db.scalar(select(func.count()).select_from(Output)) == 0


def test_cancel_between_output_writes_never_publishes_partial_output(worker, monkeypatch):
    monkeypatch.setattr(tasks, "_get_pipeline", lambda: SimpleNamespace(run=lambda *args: result_image()))
    save_image = worker.storage.save_image
    saved = []

    def cancel_after_first_save(image, key):
        saved.append(key)
        saved_key = save_image(image, key)
        mutate_job(worker, status="cancelled", deleted_at=utcnow())
        return saved_key

    monkeypatch.setattr(worker.storage, "save_image", cancel_after_first_save)
    tasks.process_job.run(worker.job_id)
    assert len(saved) == 1
    assert not worker.storage.resolve(saved[0]).exists()
    assert read_job(worker).status == "cancelled"
    with worker.db() as db:
        assert db.scalar(select(func.count()).select_from(Output)) == 0


def test_expired_lease_fences_old_attempt_and_recovers_in_isolated_directory(worker, monkeypatch):
    original = tasks._claim_job(worker.job_id)
    worker.storage.save_image(result_image().image, f"{original.prefix}/image.png")
    mutate_job(worker, lease_expires_at=utcnow() - timedelta(seconds=1))
    assert tasks._touch(original, "generation", 80) is False
    counts = tasks.recover_jobs.run()
    assert counts == {"requeued": 1, "failed": 0, "published": 1}
    assert not worker.storage.resolve(original.prefix).exists()
    replacement = tasks._claim_job(worker.job_id)
    assert replacement.run_token != original.run_token
    assert replacement.attempts == 2
    assert tasks._finish(original, {}, {}) is False
    assert tasks._touch(original, "generation", 90) is False
    assert read_job(worker).run_token == replacement.run_token


def test_expired_final_attempt_fails_without_another_publish(worker, settings):
    mutate_job(worker, attempts=settings.job_max_attempts - 1)
    claim = tasks._claim_job(worker.job_id)
    assert claim.attempts == settings.job_max_attempts
    mutate_job(worker, lease_expires_at=utcnow() - timedelta(seconds=1))
    assert tasks.recover_jobs.run() == {"requeued": 0, "failed": 1, "published": 0}
    assert read_job(worker).status == "failed"
    assert read_job(worker).error == tasks.PUBLIC_EXHAUSTED
    assert tasks._claim_job(worker.job_id) is None


def test_unexpected_errors_retry_to_bound_and_never_expose_details(worker, settings, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("SECRET_TOKEN=/private/user-photo.png")

    monkeypatch.setattr(tasks, "_get_pipeline", lambda: SimpleNamespace(run=fail))
    for attempt in range(settings.job_max_attempts):
        tasks.process_job.run(worker.job_id)
        job = read_job(worker)
        assert job.attempts == attempt + 1
        assert job.status == ("failed" if attempt + 1 == settings.job_max_attempts else "queued")
        assert job.error == tasks.PUBLIC_FAILURE
    assert "SECRET_TOKEN" not in caplog.text
    with worker.db() as db:
        assert all("SECRET_TOKEN" not in str(log.details) for log in db.scalars(select(AuditLog)))
    assert tasks.recover_jobs.run()["published"] == 0


def test_soft_time_limit_is_recorded_as_public_timeout(worker, monkeypatch):
    def time_out(*args):
        raise SoftTimeLimitExceeded()

    monkeypatch.setattr(tasks, "_get_pipeline", lambda: SimpleNamespace(run=time_out))
    tasks.process_job.run(worker.job_id)
    assert read_job(worker).error == tasks.PUBLIC_TIMEOUT
    assert read_job(worker).status == "queued"


def test_heartbeat_cannot_renew_past_absolute_deadline(worker, monkeypatch):
    claim = tasks._claim_job(worker.job_id)
    monkeypatch.setattr(tasks, "utcnow", lambda: claim.deadline)
    assert tasks._touch(claim) is False
    with pytest.raises(tasks.JobAborted):
        tasks.LeaseGuard(claim).progress("generation", 60)
    assert tasks._finish(claim, {}, {}) is False


def test_cleanup_preserves_output_when_commit_response_was_lost(worker):
    claim = tasks._claim_job(worker.job_id)
    keys = {
        name: worker.storage.save_image(getattr(result_image(), name), f"{claim.prefix}/{name}.png")
        for name in ("image", "segmentation", "depth", "lighting")
    }
    assert tasks._finish(claim, keys, {}) is True
    tasks._cleanup_attempt(claim)
    assert worker.storage.resolve(keys["image"]).exists()
    assert read_job(worker).status == "completed"


def test_recovery_cleans_cancelled_worker_that_died_before_callback(worker):
    claim = tasks._claim_job(worker.job_id)
    partial = worker.storage.save_image(result_image().image, f"{claim.prefix}/partial.png")
    mutate_job(worker, status="cancelled", deleted_at=utcnow(), lease_expires_at=utcnow() - timedelta(seconds=1))
    assert tasks.recover_jobs.run()["published"] == 0
    assert not worker.storage.resolve(partial).exists()
    assert not worker.storage.resolve(worker.source_key).exists()
    assert read_job(worker).run_token is None
