"""Create a local .env with independent random secrets; never overwrite one."""

import os
import secrets
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    destination = root / ".env"
    if destination.exists():
        print(".env already exists; left unchanged.")
        return
    values = {
        "SECRET_KEY": secrets.token_urlsafe(48),
        "POSTGRES_PASSWORD": secrets.token_urlsafe(32),
        "REDIS_PASSWORD": secrets.token_urlsafe(32),
    }
    values["DATABASE_URL"] = (
        f"postgresql+psycopg://deepscene:{values['POSTGRES_PASSWORD']}@localhost:5432/deepscene"
    )
    values["REDIS_URL"] = f"redis://:{values['REDIS_PASSWORD']}@localhost:6379/0"
    values["CELERY_RESULT_BACKEND"] = f"redis://:{values['REDIS_PASSWORD']}@localhost:6379/1"
    lines = []
    for line in (root / ".env.example").read_text(encoding="utf-8").splitlines():
        key = line.split("=", 1)[0]
        lines.append(f"{key}={values[key]}" if key in values else line)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    print("Created .env with random secrets.")


if __name__ == "__main__":
    main()
