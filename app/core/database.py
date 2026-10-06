"""Process-local SQLAlchemy sessions. Never retain a session during inference."""

from collections.abc import Generator
from datetime import UTC, datetime

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


_url = get_settings().database_url
_options = {"check_same_thread": False} if _url.startswith("sqlite") else {"connect_timeout": 5}
engine = create_engine(_url, pool_pre_ping=True, pool_recycle=300, connect_args=_options)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


if _url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _sqlite_foreign_keys(connection, _record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")


def get_db() -> Generator[Session, None, None]:
    with SessionLocal() as session:
        yield session
