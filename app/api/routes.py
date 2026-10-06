"""HTTP endpoints. Queue dispatch follows a durable database state transition."""

import hashlib
import io
import logging
import warnings
from functools import lru_cache
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from redis import Redis
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.api.dependencies import CurrentUser, Database
from app.api.schemas import (
    ErrorResponse,
    GenerateRequest,
    HealthResponse,
    JobResponse,
    JobStatusResponse,
    RegisterRequest,
    TokenResponse,
    UploadResponse,
    UserResponse,
)
from app.core.config import get_settings
from app.core.database import utcnow
from app.core.rate_limit import enforce_rate_limit
from app.core.security import create_access_token, hash_password, verify_password
from app.core.storage import Storage, get_storage
from app.models import AuditLog, Image, Job, Output, User
from app.workers.tasks import enqueue_job

logger = logging.getLogger(__name__)
router = APIRouter()
StorageDependency = Annotated[Storage, Depends(get_storage)]
AUTH_ERRORS = {
    401: {"model": ErrorResponse, "description": "Missing, expired, or invalid bearer token"},
    429: {"model": ErrorResponse, "description": "Request limit exceeded; see Retry-After"},
    503: {"model": ErrorResponse, "description": "A required service is unavailable"},
}
JOB_ERRORS = {**AUTH_ERRORS, 404: {"model": ErrorResponse, "description": "Job does not exist"}}


def _auth_limit(request: Request) -> None:
    address = request.client.host if request.client else "unknown"
    enforce_rate_limit(f"auth:{address}", get_settings().auth_rate_limit_per_minute)


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    # Unknown accounts still perform a password hash verification.
    return hash_password(str(uuid4()))


def _owned_job(db: Database, job_id: str, user_id: str, *, lock: bool = False) -> Job:
    query = select(Job).where(Job.id == job_id, Job.user_id == user_id, Job.deleted_at.is_(None))
    if lock:
        query = query.with_for_update()
    job = db.scalar(query)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _job_response(job: Job) -> JobResponse:
    return JobResponse(
        job_id=job.id,
        image_id=job.image_id,
        status=job.status,
        params=job.params,
        progress=job.progress,
        stage=job.stage,
        error=job.error,
        attempts=job.attempts,
        created_at=job.created_at,
        updated_at=job.updated_at,
        queued_at=job.queued_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        result_url=f"/jobs/{job.id}/result" if job.status == "completed" else None,
    )


@router.post(
    "/auth/register",
    tags=["Authentication"],
    status_code=201,
    response_model=UserResponse,
    responses={409: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def register(payload: RegisterRequest, request: Request, db: Database) -> User:
    """Create an account with a 12–128 character password."""
    _auth_limit(request)
    user = User(id=str(uuid4()), email=str(payload.email), password_hash=hash_password(payload.password), is_active=True)
    db.add(user)
    try:
        db.flush()
        db.add(AuditLog(user_id=user.id, event="user.registered", details={}))
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="An account with this email already exists") from None
    db.refresh(user)
    return user


@router.post("/auth/login", tags=["Authentication"], response_model=TokenResponse, responses=AUTH_ERRORS)
def login(
    request: Request,
    db: Database,
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> TokenResponse:
    """Exchange an email (the OAuth2 username field) and password for a bearer JWT."""
    _auth_limit(request)
    if len(form.username) > 320 or not 1 <= len(form.password) <= 128:
        raise HTTPException(status_code=401, detail="Incorrect email or password", headers={"WWW-Authenticate": "Bearer"})
    user = db.scalar(select(User).where(User.email == form.username.strip().casefold()))
    password_hash = user.password_hash if user else _dummy_password_hash()
    valid_password = verify_password(form.password, password_hash)
    if not user or not valid_password or not user.is_active:
        raise HTTPException(status_code=401, detail="Incorrect email or password", headers={"WWW-Authenticate": "Bearer"})
    db.add(AuditLog(user_id=user.id, event="user.login", details={}))
    db.commit()
    return TokenResponse(
        access_token=create_access_token(user.id),
        expires_in=get_settings().access_token_expire_minutes * 60,
    )


def _decode_upload(file: UploadFile) -> PILImage.Image:
    settings = get_settings()
    maximum = settings.max_upload_mb * 1024 * 1024
    buffer = io.BytesIO()
    try:
        while True:
            chunk = file.file.read(min(1024 * 1024, maximum + 1 - buffer.tell()))
            if not chunk:
                break
            buffer.write(chunk)
            if buffer.tell() > maximum:
                raise HTTPException(status_code=413, detail=f"Image exceeds {settings.max_upload_mb} MiB limit")
    finally:
        file.file.close()
    if not buffer.tell():
        raise HTTPException(status_code=422, detail="Image file is empty")
    buffer.seek(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PILImage.DecompressionBombWarning)
            with PILImage.open(buffer) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(status_code=415, detail="Only JPEG, PNG, and WebP images are supported")
                if getattr(source, "is_animated", False):
                    raise HTTPException(status_code=415, detail="Animated images are not supported")
                width, height = source.size
                if width * height > settings.max_image_pixels or max(width, height) > settings.max_image_side:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the configured limit")
                source.load()
                oriented = ImageOps.exif_transpose(source)
                rgba = oriented.convert("RGBA")
                # A new canvas strips EXIF/ICC/text metadata and flattens alpha consistently.
                normalized = PILImage.new("RGB", rgba.size, "white")
                normalized.paste(rgba, mask=rgba.getchannel("A"))
                return normalized
    except (PILImage.DecompressionBombError, PILImage.DecompressionBombWarning):
        raise HTTPException(status_code=413, detail="Image pixel count is too large") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(status_code=422, detail="Image data is invalid or incomplete") from None
    finally:
        buffer.close()


def _safe_delete(storage: Storage, key: str) -> None:
    try:
        storage.delete(key)
    except (OSError, ValueError):
        logger.exception("Could not remove a stored artifact")


@router.post(
    "/image/upload",
    tags=["Images"],
    status_code=201,
    response_model=UploadResponse,
    responses={**AUTH_ERRORS, 413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}},
)
def upload_image(
    db: Database,
    user: CurrentUser,
    storage: StorageDependency,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or WebP; normalized to metadata-free RGB PNG")],
) -> UploadResponse:
    """Validate and store an image, creating a draft job ready for generation parameters."""
    normalized = _decode_upload(file)
    image_id, job_id = str(uuid4()), str(uuid4())
    key = storage.new_key(user.id, job_id, "source.png")
    try:
        storage.save_image(normalized, key)
        digest = hashlib.sha256()
        with storage.resolve(key).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        filename = (file.filename or "image").replace("\\", "/").rsplit("/", 1)[-1]
        filename = "".join(char for char in filename if char.isprintable())[:255] or "image"
        image = Image(
            id=image_id,
            user_id=user.id,
            storage_key=key,
            original_filename=filename,
            content_type="image/png",
            width=normalized.width,
            height=normalized.height,
            sha256=digest.hexdigest(),
        )
        db.add(image)
        db.flush()
        db.add(Job(id=job_id, user_id=user.id, image_id=image_id, status="awaiting_input", params={}, progress=0, stage="awaiting_input"))
        db.flush()
        db.add(AuditLog(user_id=user.id, job_id=job_id, event="image.uploaded", details={"image_id": image_id}))
        db.commit()
    except Exception:
        db.rollback()
        _safe_delete(storage, key)
        raise
    finally:
        normalized.close()
    return UploadResponse(image_id=image_id, job_id=job_id, width=image.width, height=image.height)


@router.post(
    "/image/generate",
    tags=["Images"],
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    responses={**JOB_ERRORS, 409: {"model": ErrorResponse, "description": "Job has already been submitted or completed"}},
)
def generate(payload: GenerateRequest, db: Database, user: CurrentUser) -> JobResponse:
    """Queue a draft or failed job. A durable database outbox retries broker outages."""
    job = _owned_job(db, str(payload.job_id), user.id)
    now = utcnow()
    changed = db.execute(
        update(Job)
        .where(Job.id == job.id, Job.user_id == user.id, Job.deleted_at.is_(None), Job.status.in_(["awaiting_input", "failed"]))
        .values(
            status="queued",
            params=payload.model_dump(mode="json", exclude={"job_id"}),
            progress=0,
            stage="queued",
            error=None,
            attempts=0,
            task_id=None,
            run_token=None,
            lease_expires_at=None,
            queued_at=now,
            started_at=None,
            completed_at=None,
            updated_at=now,
        )
    ).rowcount
    if changed != 1:
        db.rollback()
        raise HTTPException(status_code=409, detail="Only draft or failed jobs can be submitted")
    db.add(AuditLog(user_id=user.id, job_id=job.id, event="job.queued", details={}))
    db.commit()
    db.refresh(job)
    response = _job_response(job)
    try:
        enqueue_job(job.id)
    except Exception:
        # The committed queued row remains recoverable by the periodic dispatcher.
        logger.exception("Immediate publication failed for job %s; outbox recovery will retry", job.id)
    return response


@router.get("/jobs/{job_id}", tags=["Jobs"], response_model=JobResponse, responses=JOB_ERRORS)
def get_job(job_id: UUID, db: Database, user: CurrentUser) -> JobResponse:
    """Read this account's job, its generation parameters, and its result URL."""
    job = _owned_job(db, str(job_id), user.id)
    response = _job_response(job)
    if job.status == "completed":
        response.result_metadata = db.scalar(
            select(Output.metadata_json).where(Output.job_id == job.id, Output.user_id == user.id)
        )
    return response


@router.get("/jobs/{job_id}/status", tags=["Jobs"], response_model=JobStatusResponse, responses=JOB_ERRORS)
def get_job_status(job_id: UUID, db: Database, user: CurrentUser) -> JobStatusResponse:
    """Poll progress (0–100), processing stage, and any sanitized failure message."""
    return JobStatusResponse.model_validate(_job_response(_owned_job(db, str(job_id), user.id)).model_dump())


@router.get(
    "/jobs/{job_id}/result",
    tags=["Jobs"],
    response_class=FileResponse,
    responses={
        **JOB_ERRORS,
        200: {"description": "Generated PNG", "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}},
        409: {"model": ErrorResponse, "description": "The result is not ready"},
    },
)
def get_result(job_id: UUID, db: Database, user: CurrentUser, storage: StorageDependency) -> FileResponse:
    """Download the generated image using the same bearer authentication as polling."""
    job = _owned_job(db, str(job_id), user.id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="The result is not ready")
    output = db.scalar(select(Output).where(Output.job_id == job.id, Output.user_id == user.id))
    if output is None or not storage.resolve(output.image_key).is_file():
        raise HTTPException(status_code=404, detail="Result artifact not found")
    return FileResponse(
        storage.resolve(output.image_key),
        media_type="image/png",
        filename=f"deepscene-{job.id}.png",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.delete("/jobs/{job_id}", tags=["Jobs"], status_code=204, response_class=Response, responses=JOB_ERRORS)
def delete_job(job_id: UUID, db: Database, user: CurrentUser, storage: StorageDependency) -> Response:
    """Hide a job and cancel active work cooperatively. In-flight inference may finish its current stage."""
    job = _owned_job(db, str(job_id), user.id, lock=True)
    was_running = job.status == "running"
    job.deleted_at = utcnow()
    job.updated_at = job.deleted_at
    if job.status in {"awaiting_input", "queued", "running"}:
        job.status = "cancelled"
        job.stage = "cancelled"
    db.add(AuditLog(user_id=user.id, job_id=job.id, event="job.deleted", details={"was_running": was_running}))
    db.commit()
    if not was_running:
        try:
            # Job/user IDs are server-generated UUIDs; Storage confines the directory.
            storage.delete_tree(f"{user.id}/{job.id}")
        except (OSError, ValueError):
            logger.exception("Could not remove deleted job artifacts for %s", job.id)
    return Response(status_code=204)


def ping_redis() -> None:
    with Redis.from_url(get_settings().redis_url, socket_connect_timeout=2, socket_timeout=2) as client:
        client.ping()


@router.get("/health", tags=["Operations"], response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(db: Database) -> HealthResponse | JSONResponse:
    """Check database and Redis connectivity without loading AI models."""
    database_state, redis_state = "ok", "ok"
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        db.rollback()
        database_state = "unavailable"
        logger.warning("Database health check failed", exc_info=True)
    try:
        ping_redis()
    except Exception:
        redis_state = "unavailable"
        logger.warning("Redis health check failed", exc_info=True)
    result = HealthResponse(
        status="healthy" if database_state == redis_state == "ok" else "unhealthy",
        database=database_state,
        redis=redis_state,
    )
    if result.status == "unhealthy":
        return JSONResponse(status_code=503, content=result.model_dump())
    return result
