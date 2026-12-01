"""PostgreSQL connection and job file storage helpers."""

from contextlib import contextmanager
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

DEFAULT_DATABASE_URL = "postgresql://doppel:doppel@localhost:5432/doppel"


def database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def storage_root() -> Path:
    root = Path(os.getenv("DOPPEL_STORAGE_DIR", "var/jobs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def fsync_dir(path: Path) -> None:
    directory = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def connection():
    conn = psycopg.connect(database_url(), row_factory=dict_row)
    try:
        with conn.transaction():
            yield conn
    finally:
        conn.close()
