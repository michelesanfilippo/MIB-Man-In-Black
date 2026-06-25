"""
Cross-platform file lock (advisory, exclusive).

Usage:
    with file_lock(path / ".lock", timeout=5.0):
        ... critical section ...

- Windows: uses msvcrt.locking on a dedicated .lock file
- POSIX:   uses fcntl.flock (non-blocking with manual retry)
- Raises TimeoutError if the lock cannot be acquired within `timeout` seconds.
"""
from __future__ import annotations
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def file_lock(lock_path: Path, timeout: float = 5.0):
    """
    Acquire an exclusive advisory lock on `lock_path`.
    Creates the file if it does not exist.
    Releases the lock on exit (including on exception).
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    if sys.platform == "win32":
        with _lock_windows(lock_path, timeout):
            yield
    else:
        with _lock_posix(lock_path, timeout):
            yield


@contextmanager
def _lock_windows(lock_path: Path, timeout: float):
    import msvcrt

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise TimeoutError(
                        f"Could not acquire MIB lock at {lock_path} within {timeout}s"
                    )
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except Exception:
                pass
    finally:
        os.close(fd)


@contextmanager
def _lock_posix(lock_path: Path, timeout: float):
    import fcntl

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise TimeoutError(
                        f"Could not acquire MIB lock at {lock_path} within {timeout}s"
                    )
                time.sleep(0.05)
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except Exception:
                pass
    finally:
        os.close(fd)
