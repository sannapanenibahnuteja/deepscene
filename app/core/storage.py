"""Atomic local/shared-volume storage with confined, server-generated keys."""

import json
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path, PurePosixPath
from uuid import UUID

from PIL import Image

from app.core.config import get_settings


class Storage:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().storage_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, key: str) -> Path:
        normalized = PurePosixPath(key)
        if (
            not key or "\\" in key or ":" in key or normalized.is_absolute()
            or ".." in normalized.parts or normalized == PurePosixPath(".")
        ):
            raise ValueError("Invalid storage key")
        target = (self.root / Path(*normalized.parts)).resolve()
        if not target.is_relative_to(self.root) or target == self.root:
            raise ValueError("Storage key escapes the configured root")
        return target

    def new_key(self, user_id: str, job_id: str, filename: str) -> str:
        user_id, job_id = str(UUID(user_id)), str(UUID(job_id))
        key = f"{user_id}/{job_id}/{filename}"
        self.resolve(key)
        return key

    def _write(self, key: str, writer) -> str:
        target = self.resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".writing-", dir=target.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                writer(stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return key

    def save_image(self, image: Image.Image, key: str) -> str:
        return self._write(key, lambda stream: image.save(stream, format="PNG"))

    def save_json(self, data: dict, key: str) -> str:
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        return self._write(key, lambda stream: stream.write(payload))

    def delete(self, key: str) -> None:
        self.resolve(key).unlink(missing_ok=True)

    def delete_tree(self, prefix: str) -> None:
        target = self.resolve(prefix)
        if target.exists():
            shutil.rmtree(target)


@lru_cache
def get_storage() -> Storage:
    return Storage()
