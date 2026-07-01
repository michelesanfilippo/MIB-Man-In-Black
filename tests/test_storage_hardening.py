"""
Tests for Fase 1 — Storage hardening:
  - F1-I1: atomic writes (safe_write_text)
  - F1-I2: file lock (file_lock)
  - F1-I3: schema versioning + migration
  - F1-I4: cleanup archive in session_end
  - F1-I5: snapshot creation and pruning
"""
from __future__ import annotations
import tarfile
import threading
from datetime import date, timedelta
from unittest.mock import patch

import pytest
import yaml

from mib.core.models import MemoryType
from mib.migrations import migrate_file, migrate_agent_dir
from mib.utils.atomic import safe_write_text
from mib.utils.lock import file_lock
from mib.utils.snapshot import (
    create_snapshot, _prune_snapshots, should_snapshot,
    RETENTION_COUNT,
)
from tests.conftest import make_entry


# ── F1-I1: safe_write_text ────────────────────────────────────────────────────

def test_safe_write_creates_file(tmp_path):
    p = tmp_path / "out.yaml"
    safe_write_text(p, "hello: world")
    assert p.read_text() == "hello: world"


def test_safe_write_no_tmp_residue_on_success(tmp_path):
    p = tmp_path / "out.yaml"
    safe_write_text(p, "content")
    tmp = p.with_suffix(".yaml.tmp")
    assert not tmp.exists()


def test_safe_write_overwrites_existing(tmp_path):
    p = tmp_path / "out.yaml"
    p.write_text("old")
    safe_write_text(p, "new")
    assert p.read_text() == "new"


def test_safe_write_fsync_oserror_is_swallowed(tmp_path):
    """OSError from os.fsync (Windows Errno 22) must not propagate — write still succeeds."""
    p = tmp_path / "out.yaml"
    with patch("os.fsync", side_effect=OSError(22, "Invalid argument")):
        safe_write_text(p, "hello: world")
    assert p.read_text() == "hello: world"


def test_safe_write_original_intact_on_error(tmp_path):
    p = tmp_path / "out.yaml"
    p.write_text("original")
    with patch("os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            safe_write_text(p, "new")
    assert p.read_text() == "original"
    # tmp file should be cleaned up
    tmp = p.with_suffix(".yaml.tmp")
    assert not tmp.exists()


# ── F1-I2: file_lock ─────────────────────────────────────────────────────────

def test_file_lock_acquires_and_releases(tmp_path):
    lock_path = tmp_path / ".lock"
    with file_lock(lock_path, timeout=2.0):
        assert lock_path.exists()
    # After exit, lock file still exists (not deleted) — that's expected


def test_file_lock_creates_parent_dir(tmp_path):
    lock_path = tmp_path / "nested" / "dir" / ".lock"
    with file_lock(lock_path, timeout=2.0):
        assert lock_path.exists()


def test_file_lock_allows_sequential_reacquire(tmp_path):
    lock_path = tmp_path / ".lock"
    with file_lock(lock_path, timeout=2.0):
        pass
    with file_lock(lock_path, timeout=2.0):
        pass  # Should not raise


def test_file_lock_serializes_threads(tmp_path):
    """Two threads both acquire the lock — results must be consistent."""
    lock_path = tmp_path / ".lock"
    counter_file = tmp_path / "counter.txt"
    counter_file.write_text("0")
    errors = []

    def increment():
        try:
            with file_lock(lock_path, timeout=5.0):
                val = int(counter_file.read_text())
                counter_file.write_text(str(val + 1))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=increment) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert counter_file.read_text() == "10"


# ── F1-I3: schema versioning + migration ──────────────────────────────────────

def test_migrate_file_adds_schema_version(tmp_path):
    """Legacy YAML (no schema_version) should get schema_version: 1 added."""
    p = tmp_path / "knowledge.yaml"
    legacy = [
        {"id": "k-1", "type": "knowledge", "content": "test",
         "confidence": 0.8, "created_at": "2026-01-01", "last_reinforced": "2026-01-01"}
    ]
    p.write_text(yaml.dump(legacy), encoding="utf-8")

    changed = migrate_file(p)

    assert changed is True
    result = yaml.safe_load(p.read_text())
    assert result[0]["schema_version"] == 1


def test_migrate_file_idempotent(tmp_path):
    """Running migrate twice should not double-add the field."""
    p = tmp_path / "knowledge.yaml"
    data = [{"schema_version": 1, "id": "k-1", "type": "knowledge", "content": "x",
             "confidence": 0.8, "created_at": "2026-01-01", "last_reinforced": "2026-01-01"}]
    p.write_text(yaml.dump(data), encoding="utf-8")

    changed = migrate_file(p)
    assert changed is False


def test_migrate_file_creates_backup(tmp_path):
    p = tmp_path / "knowledge.yaml"
    legacy = [{"id": "k-1", "type": "knowledge", "content": "x",
               "confidence": 0.8, "created_at": "2026-01-01", "last_reinforced": "2026-01-01"}]
    p.write_text(yaml.dump(legacy), encoding="utf-8")

    migrate_file(p)

    backup = p.with_suffix(".yaml.bak.v0")
    assert backup.exists()
    original = yaml.safe_load(backup.read_text())
    assert "schema_version" not in original[0]


def test_migrate_file_nonexistent_returns_false(tmp_path):
    assert migrate_file(tmp_path / "nonexistent.yaml") is False


def test_migrate_agent_dir_counts_migrated(tmp_path):
    agent_dir = tmp_path / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "archive").mkdir()
    (agent_dir / "telemetry").mkdir()

    legacy = [{"id": "k-1", "type": "knowledge", "content": "x",
               "confidence": 0.8, "created_at": "2026-01-01", "last_reinforced": "2026-01-01"}]
    (agent_dir / "knowledge.yaml").write_text(yaml.dump(legacy), encoding="utf-8")
    (agent_dir / "facts.yaml").write_text(yaml.dump(legacy), encoding="utf-8")

    count = migrate_agent_dir(agent_dir)
    assert count == 2


def test_new_entries_have_schema_version(tmp_path):
    """Entries saved by MemoryStore should include schema_version: 1."""
    from mib.memory.store import MemoryStore
    store = MemoryStore(tmp_path)
    entry = make_entry("k-1", MemoryType.KNOWLEDGE, "test", 0.8)
    store.save_entries(MemoryType.KNOWLEDGE, [entry])

    raw = yaml.safe_load((tmp_path / "knowledge.yaml").read_text())
    assert raw[0]["schema_version"] == 1


# ── F1-I4: cleanup archive in session_end ────────────────────────────────────

def test_cleanup_archive_runs_in_session_end(tmp_path):
    """Expired archive entries should be removed after session_end."""
    from mib.core.engine import MIB
    from tests.conftest import null_llm

    mib = MIB(agent="test", base_dir=tmp_path, llm_client=null_llm())

    # Plant an expired archived entry
    archive_dir = tmp_path / "agents" / "test" / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    expired = [{
        "id": "arch-abc123",
        "original_id": "k-expired",
        "type": "knowledge",
        "content": "expired entry",
        "archived_at": yesterday,
        "reason": "low_confidence",
        "ttl_days": 1,
        "expires_at": yesterday,
        "recall_triggers": [],
        "shadow_hold": False,
    }]
    archive_file = archive_dir / "2026-01.yaml"
    archive_file.write_text(yaml.dump(expired), encoding="utf-8")

    mib.session_end(events=[], session_transcript="")

    # The expired entry should be gone
    remaining = yaml.safe_load(archive_file.read_text()) or []
    assert all(e.get("original_id") != "k-expired" for e in remaining)


# ── F1-I5: snapshot ───────────────────────────────────────────────────────────

def test_create_snapshot_produces_tar_gz(tmp_path):
    agent_dir = tmp_path / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "knowledge.yaml").write_text("- id: k-1", encoding="utf-8")

    snapshots_dir = tmp_path / "snapshots"
    with patch("mib.utils.snapshot._snapshots_dir", return_value=snapshots_dir):
        result = create_snapshot(agent_dir)

    assert result is not None
    assert result.suffix == ".gz"
    assert tarfile.is_tarfile(result)


def test_prune_snapshots_keeps_retention(tmp_path):
    sdir = tmp_path / "snapshots"
    sdir.mkdir()
    # Create RETENTION_COUNT + 3 fake snapshots
    for i in range(RETENTION_COUNT + 3):
        (sdir / f"2026-0{i+1:02d}-01.tar.gz").write_text("x")

    _prune_snapshots(sdir)

    remaining = list(sdir.glob("*.tar.gz"))
    assert len(remaining) == RETENTION_COUNT


def test_should_snapshot_true_when_no_snapshots(tmp_path):
    with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path / "empty"):
        assert should_snapshot() is True


def test_should_snapshot_false_when_recent(tmp_path):
    sdir = tmp_path / "snapshots"
    sdir.mkdir()
    today = date.today().isoformat()
    (sdir / f"{today}.tar.gz").write_text("x")
    with patch("mib.utils.snapshot._snapshots_dir", return_value=lambda: sdir):
        # Patch _last_snapshot_date directly since it internally calls _snapshots_dir()
        with patch("mib.utils.snapshot._last_snapshot_date", return_value=date.today()):
            assert should_snapshot() is False
