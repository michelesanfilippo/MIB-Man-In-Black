"""
Atomic file write: write to a temp file, fsync, then os.replace.
os.replace is atomic on POSIX and atomic enough on Windows (same volume).
"""
from __future__ import annotations
import os
from pathlib import Path


def safe_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """
    Write `content` to `path` atomically via a sibling .tmp file.

    Guarantees:
    - If the process dies mid-write, the original file is untouched.
    - No partial reads of the destination file by concurrent readers.
    - Works on Windows, macOS, and Linux.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(content, encoding=encoding)
        # fsync so the OS flushes to disk before we rename
        with open(tmp, "r+b") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        # Best-effort cleanup of the temp file on any failure
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise
