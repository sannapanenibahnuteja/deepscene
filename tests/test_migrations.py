"""Apply the migration, compare it to the ORM, then roll it back."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from app.core.config import get_settings


def test_migration_upgrade_schema_consistency_and_downgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'migrations.sqlite').as_posix()}")
    get_settings.cache_clear()
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    try:
        command.upgrade(config, "head")
        command.check(config)
        engine = create_engine(get_settings().database_url)
        assert {"users", "jobs", "images", "outputs", "audit_logs"} <= set(inspect(engine).get_table_names())
        engine.dispose()
        command.downgrade(config, "base")
        engine = create_engine(get_settings().database_url)
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
        engine.dispose()
    finally:
        get_settings.cache_clear()
