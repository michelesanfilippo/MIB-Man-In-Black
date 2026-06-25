"""
Structured, rotating, redacting error logger for MIB hooks.

Drop-in replacement for the inline _log_hook_error used in cli.py.
- Max file size: 1 MB
- Keep last 3 rotated files
- All text is redacted before writing
- Error flag in statusbar uses a 1-hour TTL (not 24h)
"""
from __future__ import annotations
import datetime
import traceback
from pathlib import Path

from mib.utils.redact import redact

_LOG_PATH = Path.home() / ".mib" / "mib_error.log"
_MAX_BYTES = 1 * 1024 * 1024  # 1 MB
_KEEP_FILES = 3


def _rotate(log_path: Path) -> None:
    """Rotate log files: .log → .log.1 → .log.2 → .log.3 (oldest dropped)."""
    for i in range(_KEEP_FILES - 1, 0, -1):
        src = log_path.with_suffix(f".log.{i}")
        dst = log_path.with_suffix(f".log.{i + 1}")
        if src.exists():
            if dst.exists():
                dst.unlink()
            src.rename(dst)
    # Rotate main into .1
    rotated = log_path.with_suffix(".log.1")
    if rotated.exists():
        rotated.unlink()
    log_path.rename(rotated)


def log_error(hook_name: str, agent: str, exc: Exception) -> None:
    """
    Write a redacted error entry to mib_error.log with rotation.
    Falls back silently on any I/O failure.
    """
    try:
        log_path = _LOG_PATH
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Rotate if needed before writing
        if log_path.exists() and log_path.stat().st_size >= _MAX_BYTES:
            _rotate(log_path)

        raw_tb = traceback.format_exc()
        entry = (
            f"[{datetime.datetime.now().isoformat()}] "
            f"hook:{hook_name} agent:{agent}\n"
            f"{redact(raw_tb)}\n"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass


def recent_error(within_hours: int = 1) -> bool:
    """Return True if mib_error.log was modified within the given number of hours."""
    try:
        log_path = _LOG_PATH
        if not log_path.exists():
            return False
        age = datetime.datetime.now() - datetime.datetime.fromtimestamp(
            log_path.stat().st_mtime
        )
        return age.total_seconds() < within_hours * 3600
    except Exception:
        return False


def clear_errors() -> None:
    """Truncate the main error log (called by `mib doctor --clear-errors`)."""
    try:
        if _LOG_PATH.exists():
            _LOG_PATH.write_text("", encoding="utf-8")
    except Exception:
        pass
