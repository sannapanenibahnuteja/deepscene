"""Offline fixtures: real HTTP, JWT, image processing, SQL, and confined disk storage."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Module imports create engine/Celery configuration; tests must never target live services.
os.environ["ENVIRONMENT"] = "test"
os.environ["SECRET_KEY"] = "tests-only-v9KcDzfXyEoN37hWsU62jQ8rPbTm5La4"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"
os.environ["CELERY_RESULT_BACKEND"] = "redis://127.0.0.1:1/1"

from app import models  # noqa: F401 -- register tables before create_all
from app.core.config import Settings, get_settings
from app.core.database import Base, get_db
from app.core.storage import Storage, get_storage


@pytest.fixture(autouse=True)
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("MAX_IMAGE_SIDE", "512")
    monkeypatch.setenv("MAX_IMAGE_PIXELS", "262144")
    get_settings.cache_clear()
    get_storage.cache_clear()
    yield get_settings()
    get_storage.cache_clear()
    get_settings.cache_clear()


@pytest.fixture
def session_factory(settings: Settings) -> Iterator[sessionmaker[Session]]:
    engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False, autoflush=False)
    engine.dispose()


@pytest.fixture
def db(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    with session_factory() as session:
        yield session


@pytest.fixture
def storage(settings: Settings) -> Storage:
    return Storage(settings.storage_root)


@pytest.fixture
def queued_jobs() -> list[str]:
    return []


@pytest.fixture
def client(
    settings: Settings,
    session_factory: sessionmaker[Session],
    storage: Storage,
    queued_jobs: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    from app.api import dependencies, routes
    from app.main import create_app

    def database_override() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    monkeypatch.setattr(dependencies, "enforce_rate_limit", lambda *args, **kwargs: None)
    monkeypatch.setattr(routes, "enforce_rate_limit", lambda *args, **kwargs: None)
    monkeypatch.setattr(routes, "ping_redis", lambda: None)

    def enqueue(job_id: str) -> bool:
        queued_jobs.append(job_id)
        return True

    monkeypatch.setattr(routes, "enqueue_job", enqueue)
    application = create_app()
    application.dependency_overrides[get_db] = database_override
    application.dependency_overrides[get_storage] = lambda: storage
    with TestClient(application) as test_client:
        yield test_client


@pytest.fixture
def registered(client: TestClient) -> dict:
    response = client.post("/auth/register", json={"email": "editor@example.com", "password": "Correct horse 482!"})
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def auth_headers(client: TestClient, registered: dict) -> dict[str, str]:
    response = client.post("/auth/login", data={"username": registered["email"], "password": "Correct horse 482!"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
