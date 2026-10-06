"""Celery transport configuration; importing the app never loads AI weights."""

from celery import Celery
from celery.signals import worker_process_init

from app.core.config import get_settings
from app.core.logging import configure_logging

settings = get_settings()
configure_logging()

celery_app = Celery(
    "deepscene",
    broker=settings.redis_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_acks_on_failure_or_timeout=True,
    task_ignore_result=True,
    worker_prefetch_multiplier=1,
    task_time_limit=settings.task_time_limit,
    task_soft_time_limit=settings.task_soft_time_limit,
    broker_connection_retry_on_startup=True,
    broker_connection_timeout=5,
    broker_transport_options={
        "visibility_timeout": settings.queue_visibility_timeout,
        "socket_connect_timeout": 5,
        "socket_timeout": 5,
    },
    result_backend_transport_options={"visibility_timeout": settings.queue_visibility_timeout},
    visibility_timeout=settings.queue_visibility_timeout,
    result_expires=3600,
    task_routes={
        "deepscene.process_job": {"queue": "generation"},
        "deepscene.recover_jobs": {"queue": "maintenance"},
    },
    beat_schedule={
        "recover-durable-jobs": {
            "task": "deepscene.recover_jobs",
            "schedule": 30.0,
        }
    },
)


@worker_process_init.connect
def reset_database_pool_after_fork(**_kwargs) -> None:
    """Child processes must never reuse a parent's pooled database connection."""
    from app.core.database import engine

    engine.dispose(close=False)
