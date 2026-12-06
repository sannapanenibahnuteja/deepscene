"""Durable job delivery, leased execution, cancellation and fenced publication.

PostgreSQL is the job outbox. Redis messages are only notifications: duplicate or
lost deliveries cannot create simultaneous authoritative executions. Every model
attempt writes its own directory and must still own an unexpired lease to publish.
"""

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any
from uuid import uuid4

from billiard.exceptions import SoftTimeLimitExceeded
from PIL import Image as PILImage
from sqlalchemy import case, or_, select, update

from app.core.config import get_settings
from app.core.database import SessionLocal, utcnow
from app.core.storage import get_storage
from app.models import AuditLog, Image, Job, Output
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)
PUBLIC_FAILURE = "Image processing failed. Please retry the job."
PUBLIC_TIMEOUT = "Image processing exceeded its time limit. Please retry the job."
PUBLIC_EXHAUSTED = "Image processing could not finish after the maximum number of attempts."


class JobAborted(Exception):
    """The attempt was cancelled, deleted, superseded or its lease expired."""


@dataclass(frozen=True)
class Claim:
    job_id: str
    user_id: str
    run_token: str
    image_key: str | None
    params: dict[str, Any]
    attempts: int
    deadline: datetime

    @property
    def prefix(self) -> str:
        return f"{self.user_id}/{self.job_id}/{self.run_token}"


@lru_cache(maxsize=1)
def _get_pipeline():
    # This executes inside the worker child, never in the API or prefork parent.
    from app.services.pipeline import ScenePipeline

    return ScenePipeline()


def enqueue_job(job_id: str) -> bool:
    """Reserve and publish a durable queued job, without holding a DB transaction.

    A reservation that outlives a crashed publisher is retried by recovery. The
    reservation also prevents simultaneous API/beat publishers from flooding Redis.
    A broker timeout may mean delivery succeeded; duplicate deliveries are safe.
    """
    settings = get_settings()
    now = utcnow()
    cutoff = now - timedelta(seconds=settings.queued_retry_seconds)
    task_id = str(uuid4())
    try:
        with SessionLocal() as db:
            result = db.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.status == "queued",
                    Job.deleted_at.is_(None),
                    Job.attempts < settings.job_max_attempts,
                    or_(Job.task_id.is_(None), Job.queued_at.is_(None), Job.queued_at <= cutoff),
                )
                .values(task_id=task_id, queued_at=now, updated_at=now)
                .execution_options(synchronize_session=False)
            )
            reserved = result.rowcount == 1
            db.commit()
        if not reserved:
            return False
        process_job.apply_async(args=[job_id], task_id=task_id, retry=False)
        return True
    except Exception as exc:
        logger.error("Job publication failed (%s)", type(exc).__name__, extra={"job_id": job_id})
        try:
            with SessionLocal() as db:
                db.execute(
                    update(Job)
                    .where(Job.id == job_id, Job.status == "queued", Job.task_id == task_id)
                    .values(task_id=None)
                    .execution_options(synchronize_session=False)
                )
                db.commit()
        except Exception as exc:
            # Even if the database is unavailable, the reservation expires.
            logger.error("Could not clear job publication reservation (%s)", type(exc).__name__, extra={"job_id": job_id})
        return False


def _claim_job(job_id: str) -> Claim | None:
    settings = get_settings()
    now = utcnow()
    deadline = now + timedelta(seconds=settings.task_time_limit)
    run_token = str(uuid4())
    with SessionLocal() as db:
        result = db.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.status == "queued",
                Job.deleted_at.is_(None),
                Job.attempts < settings.job_max_attempts,
            )
            .values(
                status="running", stage="loading", progress=0, error=None,
                run_token=run_token, attempts=Job.attempts + 1, started_at=now,
                completed_at=None, updated_at=now,
                lease_expires_at=min(deadline, now + timedelta(seconds=settings.processing_lease_seconds)),
            )
            .execution_options(synchronize_session=False)
        )
        if result.rowcount != 1:
            db.rollback()
            return None
        job = db.get(Job, job_id)
        image_key = db.scalar(select(Image.storage_key).where(Image.id == job.image_id))
        claim = Claim(job.id, job.user_id, run_token, image_key, dict(job.params), job.attempts, deadline)
        db.add(AuditLog(user_id=job.user_id, job_id=job.id, event="job.started", details={"attempt": job.attempts}))
        db.commit()
    return claim


def _fence(claim: Claim, now: datetime):
    return (
        Job.id == claim.job_id, Job.status == "running", Job.deleted_at.is_(None),
        Job.run_token == claim.run_token, Job.lease_expires_at > now,
    )


def _touch(claim: Claim, stage: str | None = None, progress: int | None = None) -> bool:
    now = utcnow()
    if now >= claim.deadline:
        return False
    values: dict[str, Any] = {
        "lease_expires_at": min(
            claim.deadline, now + timedelta(seconds=get_settings().processing_lease_seconds)
        ),
        "updated_at": now,
    }
    if stage is not None:
        values["stage"] = stage[:64]
    if progress is not None:
        bounded = min(99, max(0, int(progress)))
        values["progress"] = case((Job.progress < bounded, bounded), else_=Job.progress)
    with SessionLocal() as db:
        result = db.execute(update(Job).where(*_fence(claim, now)).values(**values).execution_options(synchronize_session=False))
        db.commit()
        return result.rowcount == 1


class LeaseGuard:
    """Short DB heartbeats keep long model downloads/inference leased.

    The absolute deadline caps renewals, including when a development solo worker
    cannot enforce Celery's process time limit. An expired lease is never revived.
    """

    def __init__(self, claim: Claim) -> None:
        self.claim = claim
        self.stopped = threading.Event()
        self.lost = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, name=f"lease-{claim.job_id}", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, _kind, _value, _traceback) -> None:
        self.stopped.set()
        self.thread.join(timeout=6)

    def _heartbeat(self) -> None:
        interval = min(30.0, get_settings().processing_lease_seconds / 3)
        while not self.stopped.wait(interval):
            try:
                if not _touch(self.claim):
                    self.lost.set()
                    return
            except Exception as exc:
                logger.error("Job heartbeat failed (%s)", type(exc).__name__, extra={"job_id": self.claim.job_id})
                self.lost.set()
                return

    def progress(self, stage: str, percent: int) -> None:
        if self.lost.is_set() or not _touch(self.claim, stage, percent):
            raise JobAborted()


def _finish(claim: Claim, keys: dict[str, str], metadata: dict) -> bool:
    now = utcnow()
    if now >= claim.deadline:
        return False
    with SessionLocal() as db:
        result = db.execute(
            update(Job).where(*_fence(claim, now)).values(
                status="completed", progress=100, stage="completed", error=None,
                completed_at=now, updated_at=now, run_token=None, lease_expires_at=None,
            ).execution_options(synchronize_session=False)
        )
        if result.rowcount != 1:
            db.rollback()
            return False
        db.add(Output(
            user_id=claim.user_id, job_id=claim.job_id, image_key=keys["image"],
            segmentation_key=keys["segmentation"], depth_key=keys["depth"],
            lighting_key=keys["lighting"], metadata_json=metadata,
        ))
        db.add(AuditLog(user_id=claim.user_id, job_id=claim.job_id, event="job.completed", details={"attempt": claim.attempts}))
        db.commit()
    return True


def _fail(claim: Claim, *, timed_out: bool = False, permanent: bool = False, public_error: str | None = None) -> None:
    """Record only a public error category; prompts, paths and secrets stay private."""
    # Remove partial files before releasing the run token. A process killed during
    # cleanup still has a recoverable lease and attempt-directory identity.
    _cleanup_attempt(claim)
    now = utcnow()
    retry = not permanent and claim.attempts < get_settings().job_max_attempts
    with SessionLocal() as db:
        result = db.execute(
            update(Job).where(*_fence(claim, now)).values(
                status="queued" if retry else "failed", stage="retrying" if retry else "failed",
                error=public_error or (PUBLIC_TIMEOUT if timed_out else PUBLIC_FAILURE),
                task_id=None, run_token=None, lease_expires_at=None, queued_at=now,
                completed_at=None if retry else now, updated_at=now,
            ).execution_options(synchronize_session=False)
        )
        if result.rowcount == 1:
            db.add(AuditLog(
                user_id=claim.user_id, job_id=claim.job_id,
                event="job.retry_scheduled" if retry else "job.failed",
                details={"attempt": claim.attempts, "reason": "timeout" if timed_out else "processing_error"},
            ))
        db.commit()


def _cleanup_attempt(claim: Claim) -> None:
    try:
        # A commit response can be lost. Never delete an attempt already referenced
        # by a committed output, even when finalization raised a connection error.
        with SessionLocal() as db:
            image_key = db.scalar(select(Output.image_key).where(Output.job_id == claim.job_id))
            job = db.get(Job, claim.job_id)
            source_key = None
            if job is not None and job.deleted_at is not None:
                other_job = db.scalar(select(Job.id).where(Job.image_id == job.image_id, Job.deleted_at.is_(None)).limit(1))
                if other_job is None:
                    source_key = db.scalar(select(Image.storage_key).where(Image.id == job.image_id))
        if image_key is not None and image_key.startswith(f"{claim.prefix}/"):
            return
        get_storage().delete_tree(claim.prefix)
        if source_key is not None:
            get_storage().delete(source_key)
    except Exception as exc:
        logger.error("Attempt cleanup deferred (%s)", type(exc).__name__, extra={"job_id": claim.job_id})


@celery_app.task(name="deepscene.process_job")
def process_job(job_id: str) -> None:
    claim = _claim_job(job_id)
    if claim is None:
        return
    completed = False
    try:
        with LeaseGuard(claim) as guard:
            guard.progress("loading", 1)
            storage = get_storage()
            if claim.image_key is None:
                raise FileNotFoundError("Source image record is unavailable")
            with PILImage.open(storage.resolve(claim.image_key)) as source:
                image = source.convert("RGB")
            result = _get_pipeline().run(image, claim.params, guard.progress)
            guard.progress("saving", 98)
            keys = {}
            for name in ("image", "segmentation", "depth", "lighting"):
                guard.progress("saving", 98)
                keys[name] = storage.save_image(getattr(result, name), f"{claim.prefix}/{name}.png")
            storage.save_json(result.metadata, f"{claim.prefix}/metadata.json")
            guard.progress("saving", 99)
            completed = _finish(claim, keys, result.metadata)
    except JobAborted:
        logger.info("Job attempt no longer owns execution", extra={"job_id": job_id})
    except SoftTimeLimitExceeded:
        logger.warning("Job soft time limit exceeded", extra={"job_id": job_id})
        _fail(claim, timed_out=True)
    except Exception as exc:
        from app.services.errors import InferenceInputError
        logger.error("Job processing failed (%s)", type(exc).__name__, extra={"job_id": job_id})
        permanent = isinstance(exc, InferenceInputError)
        _fail(claim, permanent=permanent, public_error=str(exc) if permanent else None)
    finally:
        if not completed:
            _cleanup_attempt(claim)


@celery_app.task(name="deepscene.recover_jobs")
def recover_jobs() -> dict[str, int]:
    """Recover lost notifications and expired workers in bounded batches.

    Each expired attempt is atomically fenced before its replacement can publish.
    Competing beat instances are safe, although only one beat is needed normally.
    """
    now = utcnow()
    settings = get_settings()
    cutoff = now - timedelta(seconds=settings.queued_retry_seconds)
    counts = {"requeued": 0, "failed": 0, "published": 0}
    stale: list[Claim] = []
    with SessionLocal() as db:
        expired = db.execute(
            select(Job.id, Job.user_id, Job.run_token, Job.attempts)
            .where(Job.status == "running", Job.deleted_at.is_(None), or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now))
            .order_by(Job.lease_expires_at, Job.id).limit(500)
        ).all()
        for row in expired:
            retry = row.attempts < settings.job_max_attempts
            result = db.execute(
                update(Job).where(
                    Job.id == row.id, Job.status == "running", Job.deleted_at.is_(None),
                    Job.run_token == row.run_token,
                    or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now),
                ).values(
                    status="queued" if retry else "failed", stage="retrying" if retry else "failed",
                    run_token=None, lease_expires_at=None, task_id=None, queued_at=cutoff,
                    error=PUBLIC_EXHAUSTED if not retry else None,
                    completed_at=None if retry else now, updated_at=now,
                ).execution_options(synchronize_session=False)
            )
            if result.rowcount == 1:
                counts["requeued" if retry else "failed"] += 1
                db.add(AuditLog(user_id=row.user_id, job_id=row.id, event="job.lease_expired", details={"attempt": row.attempts, "retry": retry}))
                if row.run_token:
                    stale.append(Claim(row.id, row.user_id, row.run_token, None, {}, row.attempts, now))
        # DELETE during a worker crash cannot rely on a cooperative callback.
        # Once that cancelled attempt's lease expires, its files are reclaimable.
        cancelled = db.execute(
            select(Job.id, Job.user_id, Job.run_token, Job.attempts)
            .where(
                Job.status == "cancelled", Job.deleted_at.is_not(None), Job.run_token.is_not(None),
                or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now),
            ).order_by(Job.id).limit(500)
        ).all()
        for row in cancelled:
            changed = db.execute(
                update(Job).where(
                    Job.id == row.id, Job.status == "cancelled", Job.deleted_at.is_not(None),
                    Job.run_token == row.run_token,
                    or_(Job.lease_expires_at.is_(None), Job.lease_expires_at <= now),
                ).values(run_token=None, lease_expires_at=None, updated_at=now)
                .execution_options(synchronize_session=False)
            )
            if changed.rowcount == 1:
                stale.append(Claim(row.id, row.user_id, row.run_token, None, {}, row.attempts, now))
        # Also terminate externally queued rows that already exhausted their budget.
        exhausted = db.execute(
            update(Job).where(Job.status == "queued", Job.deleted_at.is_(None), Job.attempts >= settings.job_max_attempts)
            .values(status="failed", stage="failed", error=PUBLIC_EXHAUSTED, completed_at=now, updated_at=now, task_id=None, run_token=None, lease_expires_at=None)
            .execution_options(synchronize_session=False)
        )
        counts["failed"] += exhausted.rowcount
        db.commit()
        queued = list(db.scalars(
            select(Job.id).where(
                Job.status == "queued", Job.deleted_at.is_(None), Job.attempts < settings.job_max_attempts,
                or_(Job.queued_at.is_(None), Job.queued_at <= cutoff),
            ).order_by(Job.queued_at, Job.id).limit(500)
        ))
    for claim in stale:
        _cleanup_attempt(claim)
    for job_id in queued:
        counts["published"] += int(enqueue_job(job_id))
    return counts
