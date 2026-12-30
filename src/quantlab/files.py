"""Files that appear complete or do not appear, their digests, and locks between processes."""

import fcntl
import hashlib
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path


def sha256(file: Path) -> str:
    with file.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def appear(written: Path, place: Path) -> None:
    """Move a finished file or folder to its place. A power cut leaves all of it there, or nothing."""
    if place.exists():
        raise FileExistsError(place)
    for path in (*written.rglob("*"), written):
        _flush(path)
    place.parent.mkdir(parents=True, exist_ok=True)
    written.rename(place)
    _flush(place.parent)


def _flush(path: Path) -> None:
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


@contextmanager
def alone(lock: Path) -> Generator[None]:
    """One process at a time; the others wait. The lock ends with the process that holds it, however it dies."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with lock.open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if not _still_there(handle.fileno(), lock):
                continue  # the one before deleted this file when it finished, and somebody may hold a newer one
            try:
                yield
            finally:
                lock.unlink()
            return


def _still_there(handle: int, path: Path) -> bool:
    """Whether `path` leads to the open file. One question, because the answer to a second could be another."""
    try:
        return os.path.samestat(os.fstat(handle), path.stat())
    except FileNotFoundError:
        return False
