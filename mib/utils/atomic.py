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
        # Write, flush and fsync in a single open() so the file handle is
        # guaranteed closed before os.replace — critical on Windows where
        # an open handle causes WinError 32 (file in use).
        with open(tmp, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # Windows raises [Errno 22] on text-mode handles; fsync is
                # best-effort durability only — atomicity comes from os.replace.
                pass
        os.replace(tmp, path)
    except BaseException:
        # Best-effort cleanup of the temp file on any failure
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise
