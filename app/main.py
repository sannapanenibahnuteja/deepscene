"""DeepScene ASGI entrypoint: ``uvicorn app.main:app``."""

import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging

logger = logging.getLogger(__name__)


class RequestBodyLimitMiddleware:
    """Bound actual request bytes before multipart parsing can spool unlimited data."""

    def __init__(self, app: ASGIApp, max_upload_bytes: int) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        maximum = self.max_upload_bytes + 1024 * 1024 if scope.get("path") == "/image/upload" else 64 * 1024
        headers = dict(scope.get("headers", []))
        declared_length = headers.get(b"content-length")
        if declared_length:
            try:
                length = int(declared_length)
            except ValueError:
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if length < 0:
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if length > maximum:
                await JSONResponse({"detail": "Request body exceeds the configured limit"}, status_code=413)(scope, receive, send)
                return
        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > maximum:
                    raise HTTPException(status_code=413, detail="Request body exceeds the configured limit")
            return message

        await self.app(scope, bounded_receive, send)


@asynccontextmanager
async def lifespan(application: FastAPI):
    configure_logging()
    settings = get_settings()
    settings.storage_root.mkdir(parents=True, exist_ok=True)
    logger.info("DeepScene API starting in %s", settings.environment)
    yield
    logger.info("DeepScene API stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Context-aware object insertion with authenticated uploads and asynchronous GPU jobs. "
            "Register, obtain a bearer token using the OAuth2 password form, upload an image, "
            "submit the returned job ID with an insertion prompt, then poll and download the result. "
            "Uploads create a draft; generation starts only after prompt submission."
        ),
        lifespan=lifespan,
        openapi_tags=[
            {"name": "Authentication", "description": "Account registration and bearer JWT login"},
            {"name": "Images", "description": "Validated uploads and durable generation requests"},
            {"name": "Jobs", "description": "Account-private progress, cancellation, and PNG results"},
            {"name": "Operations", "description": "Readiness checks"},
        ],
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )
    application.add_middleware(RequestBodyLimitMiddleware, max_upload_bytes=settings.max_upload_mb * 1024 * 1024)

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = str(uuid4())
        request.state.request_id = request_id
        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith(("/auth/", "/jobs/", "/image/")):
            response.headers["Cache-Control"] = "no-store"
        logger.info(
            "request method=%s path=%s status=%s duration_ms=%.1f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            (time.monotonic() - started) * 1000,
            request_id,
        )
        return response

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error("Unhandled API failure request_id=%s", request_id, exc_info=(type(exc), exc, exc.__traceback__))
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
            headers={"X-Request-ID": request_id, "Cache-Control": "no-store"},
        )

    application.include_router(router)
    return application


app = create_app()
