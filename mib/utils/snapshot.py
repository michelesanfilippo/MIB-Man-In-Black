"""
Weekly DNA snapshots — tar.gz backups of ~/.mib/agents/<agent>/.

- Creates ~/.mib/snapshots/YYYY-MM-DD.tar.gz
- Keeps last RETENTION_COUNT snapshots (older ones are dropped)
- Triggered from session_end when >= 7 days from last snapshot
- Non-blocking: runs in a background thread, never delays session_end
"""
from __future__ import annotations
import datetime
import tarfile
import threading
from pathlib import Path

RETENTION_COUNT = 8  # ~2 months of weekly snapshots
SNAPSHOT_INTERVAL_DAYS = 7


def _snapshots_dir() -> Path:
    return Path.home() / ".mib" / "snapshots"


def _last_snapshot_date() -> datetime.date | None:
    sdir = _snapshots_dir()
    if not sdir.exists():
        return None
    files = sorted(sdir.glob("*.tar.gz"), reverse=True)
    for f in files:
        stem = f.stem  # e.g. "2026-06-18"
        try:
            return datetime.date.fromisoformat(stem)
        except ValueError:
            continue
    return None


def should_snapshot() -> bool:
    """Return True if >= SNAPSHOT_INTERVAL_DAYS since the last snapshot."""
    last = _last_snapshot_date()
    if last is None:
        return True
    return (datetime.date.today() - last).days >= SNAPSHOT_INTERVAL_DAYS


def create_snapshot(agent_dir: Path) -> Path | None:
    """
    Create a .tar.gz snapshot of `agent_dir`.
    Prunes old snapshots to keep at most RETENTION_COUNT.
    Returns the path of the created snapshot, or None on failure.
    """
    try:
        sdir = _snapshots_dir()
        sdir.mkdir(parents=True, exist_ok=True)

        today = datetime.date.today().isoformat()
        snap_path = sdir / f"{today}.tar.gz"

        with tarfile.open(snap_path, "w:gz") as tar:
            tar.add(agent_dir, arcname=agent_dir.name)

        _prune_snapshots(sdir)
        return snap_path
    except Exception:
        return None


def _prune_snapshots(sdir: Path) -> None:
    """Remove oldest snapshots beyond RETENTION_COUNT."""
    files = sorted(sdir.glob("*.tar.gz"))
    excess = len(files) - RETENTION_COUNT
    for f in files[:excess]:
        try:
            f.unlink()
        except Exception:
            pass


def maybe_snapshot_async(agent_dir: Path) -> None:
    """
    Trigger a snapshot in a background thread if the interval has elapsed.
    Returns immediately — never blocks the caller.
    """
    if not should_snapshot():
        return
    t = threading.Thread(target=create_snapshot, args=(agent_dir,), daemon=True)
    t.start()
