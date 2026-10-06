"""Security and storage boundaries independent of model downloads."""

from datetime import timedelta
from uuid import uuid4

import jwt
import pytest
from PIL import Image
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.database import utcnow
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password
from app.core.storage import Storage


def test_password_hashes_are_salted_and_verified():
    password = "correct horse battery staple"
    one, two = hash_password(password), hash_password(password)
    assert one != two
    assert password not in one
    assert verify_password(password, one)
    assert not verify_password("incorrect password", one)
    assert not verify_password(password, None)
    assert not verify_password(password, "corrupt hash")


def test_jwt_rejects_expiry_wrong_audience_and_tampering():
    user_id = str(uuid4())
    token = create_access_token(user_id)
    assert decode_access_token(token) == user_id
    settings = get_settings()
    claims = jwt.decode(token, settings.secret_key, algorithms=["HS256"], audience="deepscene-api")
    for change in (
        {"exp": utcnow() - timedelta(seconds=1)},
        {"aud": "different-service"},
        {"type": "refresh"},
        {"sub": "invalid-user-id"},
    ):
        invalid = jwt.encode({**claims, **change}, settings.secret_key, algorithm="HS256")
        with pytest.raises(ValueError):
            decode_access_token(invalid)
    segments = token.split(".")
    segments[1] = "e30"
    with pytest.raises(ValueError):
        decode_access_token(".".join(segments))


@pytest.mark.parametrize("key", ["", ".", "..", "../escape", "/absolute", "C:/outside", "a\\..\\b"])
def test_storage_rejects_escaping_keys(tmp_path, key):
    storage = Storage(tmp_path / "storage")
    with pytest.raises(ValueError):
        storage.resolve(key)


def test_storage_atomic_write_and_scoped_cleanup(tmp_path):
    storage = Storage(tmp_path / "storage")
    owner, job = str(uuid4()), str(uuid4())
    key = storage.new_key(owner, job, "attempt/image.png")
    storage.save_image(Image.new("RGB", (8, 8), "red"), key)
    with Image.open(storage.resolve(key)) as saved:
        assert saved.getpixel((0, 0)) == (255, 0, 0)
    storage.save_json({"seed": 7}, storage.new_key(owner, job, "attempt/metadata.json"))
    storage.save_image(Image.new("RGB", (8, 8), "blue"), "unrelated/image.png")
    storage.delete_tree(f"{owner}/{job}/attempt")
    assert not storage.resolve(key).exists()
    assert storage.resolve("unrelated/image.png").exists()
    assert not list(storage.root.rglob(".writing-*"))


def test_settings_reject_unsafe_secrets_and_timing():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, secret_key="a" * 48)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, secret_key="R9wq3BvXmTeY7Z1p6K2aLf8sHcDdU0nG", task_time_limit=60)
