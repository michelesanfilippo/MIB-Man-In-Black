"""
Tests for the four optimizations introduced in the performance pass:

  1. MemoryStore write-batching  — save_entries defers disk writes during a
     session; end_session() flushes all dirty types in one pass.
  2. Petitions in-session cache  — load_petitions() reads disk only once per
     session; subsequent calls return the in-memory copy.
  3. file_lock exponential backoff — _backoff_sleep grows 10→20→40ms, capped at
     200ms.
  4. Snapshot atomic rename       — create_snapshot() writes to .tmp first;
     only renames on success so crashes never leave a corrupt archive.
"""
from __future__ import annotations

import datetime
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from datetime import date, timedelta
from unittest.mock import patch, MagicMock

import pytest
import yaml

from mib.core.models import MemoryEntry, MemoryType, Petition, PetitionStatus
from mib.memory.store import MemoryStore
from mib.utils import lock as lock_mod
from mib.utils.lock import _backoff_sleep, file_lock
from mib.utils.snapshot import create_snapshot, _snapshots_dir, should_snapshot


# ── helpers ───────────────────────────────────────────────────────────────────

def _tmp_store() -> MemoryStore:
    return MemoryStore(Path(tempfile.mkdtemp()))


def _entry(eid: str, mem_type: MemoryType, content: str, confidence: float = 0.80) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today,
        last_reinforced=today,
    )


def _petition(pid: str, ea: str, eb: str) -> Petition:
    return Petition(
        id=pid,
        entries=[ea, eb],
        entry_contents=["content a", "content b"],
        created_at=date.today(),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 1. Write-batching
# ══════════════════════════════════════════════════════════════════════════════

class TestWriteBatching:

    def test_save_inside_session_does_not_write_disk(self, tmp_path):
        """During a session save_entries must NOT touch disk — only marks dirty."""
        store = MemoryStore(tmp_path)
        store.begin_session()

        entry = _entry("k1", MemoryType.KNOWLEDGE, "uses PostgreSQL")
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # File on disk must still be absent / empty (was never written yet)
        disk_file = tmp_path / "knowledge.yaml"
        if disk_file.exists():
            on_disk = yaml.safe_load(disk_file.read_text()) or []
            assert on_disk == [], "expected no disk write inside session"

        store.end_session()

    def test_end_session_flushes_dirty_types(self, tmp_path):
        """end_session() must persist all dirty types to disk."""
        store = MemoryStore(tmp_path)
        store.begin_session()

        e_k = _entry("k1", MemoryType.KNOWLEDGE, "uses PostgreSQL")
        e_c = _entry("c1", MemoryType.CONSTRAINT, "no direct pushes to main")
        store.save_entries(MemoryType.KNOWLEDGE, [e_k])
        store.save_entries(MemoryType.CONSTRAINT, [e_c])

        store.end_session()

        k_disk = yaml.safe_load((tmp_path / "knowledge.yaml").read_text()) or []
        c_disk = yaml.safe_load((tmp_path / "constraints.yaml").read_text()) or []
        assert any(d["id"] == "k1" for d in k_disk)
        assert any(d["id"] == "c1" for d in c_disk)

    def test_untouched_types_not_written(self, tmp_path):
        """Types not mutated during a session must not appear on disk."""
        store = MemoryStore(tmp_path)
        store.begin_session()
        store.save_entries(MemoryType.KNOWLEDGE, [_entry("k1", MemoryType.KNOWLEDGE, "foo")])
        store.end_session()

        # goals.yaml was never touched
        assert not (tmp_path / "goals.yaml").exists()

    def test_write_through_outside_session(self, tmp_path):
        """Outside a session save_entries must write immediately."""
        store = MemoryStore(tmp_path)
        entry = _entry("k1", MemoryType.KNOWLEDGE, "uses PostgreSQL")
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        on_disk = yaml.safe_load((tmp_path / "knowledge.yaml").read_text()) or []
        assert any(d["id"] == "k1" for d in on_disk)

    def test_cache_reflects_mutation_immediately(self, tmp_path):
        """all_active() must return the mutated list within the same session."""
        store = MemoryStore(tmp_path)
        store.begin_session()

        e1 = _entry("k1", MemoryType.KNOWLEDGE, "foo")
        e2 = _entry("k2", MemoryType.KNOWLEDGE, "bar")
        store.save_entries(MemoryType.KNOWLEDGE, [e1])
        store.save_entries(MemoryType.KNOWLEDGE, [e1, e2])  # update

        active_ids = {e.id for e in store.all_active()}
        assert "k1" in active_ids
        assert "k2" in active_ids

        store.end_session()

    def test_multiple_saves_same_type_last_wins(self, tmp_path):
        """When a type is saved multiple times within a session, only the last state lands on disk."""
        store = MemoryStore(tmp_path)
        store.begin_session()

        e_v1 = _entry("k1", MemoryType.KNOWLEDGE, "version 1")
        e_v2 = _entry("k1", MemoryType.KNOWLEDGE, "version 2")
        store.save_entries(MemoryType.KNOWLEDGE, [e_v1])
        store.save_entries(MemoryType.KNOWLEDGE, [e_v2])

        store.end_session()

        on_disk = yaml.safe_load((tmp_path / "knowledge.yaml").read_text()) or []
        assert len(on_disk) == 1
        assert on_disk[0]["content"] == "version 2"

    def test_deferred_flag_cleared_after_flush(self, tmp_path):
        """After end_session the _deferred_types set must be empty."""
        store = MemoryStore(tmp_path)
        store.begin_session()
        store.save_entries(MemoryType.KNOWLEDGE, [_entry("k1", MemoryType.KNOWLEDGE, "x")])
        store.end_session()

        assert store._deferred_types == set()

    def test_begin_session_resets_deferred(self, tmp_path):
        """begin_session() must start with a clean dirty set."""
        store = MemoryStore(tmp_path)
        store.begin_session()
        store.save_entries(MemoryType.KNOWLEDGE, [_entry("k1", MemoryType.KNOWLEDGE, "x")])
        # Don't call end_session — simulate a crash/restart with a new session
        store.begin_session()
        assert store._deferred_types == set()


# ══════════════════════════════════════════════════════════════════════════════
# 2. Petitions in-session cache
# ══════════════════════════════════════════════════════════════════════════════

class TestPetitionsCache:

    def _write_petitions_file(self, store: MemoryStore, petitions: list[Petition]) -> None:
        path = store.path / "telemetry" / "petitions.yaml"
        data = [p.model_dump(mode="json") for p in petitions]
        path.write_text(yaml.dump(data, allow_unicode=True, sort_keys=False))

    def test_load_petitions_hits_disk_once_per_session(self, tmp_path):
        """During a session load_petitions must read the file only on the first call."""
        store = MemoryStore(tmp_path)
        pet = _petition("pet-001", "e1", "e2")
        self._write_petitions_file(store, [pet])

        store.begin_session()

        call_count = 0
        original_read = Path.read_text

        def counting_read(self_path, *args, **kwargs):
            nonlocal call_count
            if "petitions.yaml" in str(self_path):
                call_count += 1
            return original_read(self_path, *args, **kwargs)

        with patch.object(Path, "read_text", counting_read):
            store.load_petitions()
            store.load_petitions()
            store.load_petitions()

        assert call_count <= 1, f"petitions.yaml read {call_count} times; expected at most 1"
        store.end_session()

    def test_load_petitions_returns_correct_data(self, tmp_path):
        """Cached load must return the same data as a fresh disk read."""
        store = MemoryStore(tmp_path)
        pet = _petition("pet-001", "e1", "e2")
        self._write_petitions_file(store, [pet])

        # Outside session (disk read)
        fresh = store.load_petitions()

        store.begin_session()
        cached_first  = store.load_petitions()
        cached_second = store.load_petitions()
        store.end_session()

        assert len(fresh) == len(cached_first) == len(cached_second) == 1
        assert fresh[0].id == cached_first[0].id == "pet-001"

    def test_save_petitions_updates_cache(self, tmp_path):
        """save_petitions must update the in-session cache, not just disk."""
        store = MemoryStore(tmp_path)
        store.begin_session()

        p1 = _petition("pet-001", "e1", "e2")
        store.save_petitions([p1])

        loaded = store.load_petitions()
        assert len(loaded) == 1
        assert loaded[0].id == "pet-001"

        store.end_session()

    def test_cache_invalidated_on_new_session(self, tmp_path):
        """A new begin_session must discard the previous petitions cache."""
        store = MemoryStore(tmp_path)
        p1 = _petition("pet-001", "e1", "e2")
        self._write_petitions_file(store, [p1])

        store.begin_session()
        store.load_petitions()  # populate cache
        store.end_session()

        # Write a new petition directly to disk between sessions
        p2 = _petition("pet-002", "e3", "e4")
        self._write_petitions_file(store, [p1, p2])

        store.begin_session()
        result = store.load_petitions()
        store.end_session()

        assert len(result) == 2

    def test_petitions_cache_none_outside_session(self, tmp_path):
        """Outside a session _petitions_cache must stay None (no cross-call leakage)."""
        store = MemoryStore(tmp_path)
        pet = _petition("pet-001", "e1", "e2")
        self._write_petitions_file(store, [pet])

        store.load_petitions()
        assert store._petitions_cache is None

    def test_pending_petitions_count_uses_cache(self, tmp_path):
        """pending_petitions_count() calls load_petitions internally — verify it uses cache."""
        store = MemoryStore(tmp_path)
        p1 = _petition("pet-001", "e1", "e2")
        self._write_petitions_file(store, [p1])

        store.begin_session()
        store.load_petitions()  # prime cache

        # Replace the disk file with empty content — if cache works, count stays 1
        (store.path / "telemetry" / "petitions.yaml").write_text("[]")

        count = store.pending_petitions_count()
        store.end_session()

        assert count == 1


# ══════════════════════════════════════════════════════════════════════════════
# 3. file_lock exponential backoff
# ══════════════════════════════════════════════════════════════════════════════

class TestExponentialBackoff:

    def test_backoff_grows_exponentially(self):
        """Each attempt should double the sleep up to the cap."""
        sleeps = []
        with patch("time.sleep", side_effect=lambda d: sleeps.append(d)):
            for attempt in range(5):
                _backoff_sleep(attempt)

        assert sleeps[0] == pytest.approx(0.010)
        assert sleeps[1] == pytest.approx(0.020)
        assert sleeps[2] == pytest.approx(0.040)
        assert sleeps[3] == pytest.approx(0.080)
        assert sleeps[4] == pytest.approx(0.160)

    def test_backoff_capped_at_max(self):
        """Sleep must never exceed _BACKOFF_MAX (200 ms)."""
        sleeps = []
        with patch("time.sleep", side_effect=lambda d: sleeps.append(d)):
            for attempt in range(15):
                _backoff_sleep(attempt)

        assert all(s <= lock_mod._BACKOFF_MAX for s in sleeps)

    def test_backoff_at_high_attempt(self):
        """Attempt 10+ must return the capped value."""
        sleeps = []
        with patch("time.sleep", side_effect=lambda d: sleeps.append(d)):
            _backoff_sleep(20)
        assert sleeps[0] == pytest.approx(lock_mod._BACKOFF_MAX)

    def test_file_lock_acquires_immediately_when_free(self, tmp_path):
        """A free lock should be acquired on the first attempt (no sleep)."""
        lock_path = tmp_path / ".lock"
        sleeps = []
        with patch("time.sleep", side_effect=lambda d: sleeps.append(d)):
            with file_lock(lock_path, timeout=1.0):
                pass
        assert sleeps == [], f"unexpected sleeps: {sleeps}"

    def test_file_lock_timeout_raises(self, tmp_path):
        """If the lock cannot be acquired within timeout, TimeoutError is raised."""
        lock_path = tmp_path / ".lock"

        acquired = threading.Event()
        release  = threading.Event()

        def hold_lock():
            with file_lock(lock_path, timeout=5.0):
                acquired.set()
                release.wait(timeout=3.0)

        t = threading.Thread(target=hold_lock, daemon=True)
        t.start()
        acquired.wait(timeout=2.0)

        with pytest.raises(TimeoutError):
            with file_lock(lock_path, timeout=0.05):
                pass

        release.set()
        t.join(timeout=2.0)

    def test_file_lock_reentrant_after_release(self, tmp_path):
        """Lock must be re-acquirable after being released."""
        lock_path = tmp_path / ".lock"
        with file_lock(lock_path, timeout=1.0):
            pass
        # Second acquisition must succeed without error
        with file_lock(lock_path, timeout=1.0):
            pass


# ══════════════════════════════════════════════════════════════════════════════
# 4. Snapshot atomic rename
# ══════════════════════════════════════════════════════════════════════════════

class TestSnapshotAtomic:

    def test_creates_valid_snapshot(self, tmp_path):
        """create_snapshot must return a non-empty .tar.gz at the expected path."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        (agent_dir / "knowledge.yaml").write_text("- id: k1\n")

        snap_dir = tmp_path / "snapshots"

        with patch("mib.utils.snapshot._snapshots_dir", return_value=snap_dir):
            result = create_snapshot(agent_dir)

        assert result is not None
        assert result.exists()
        assert result.suffix == ".gz"
        assert result.stat().st_size > 0

    def test_no_tmp_file_left_on_success(self, tmp_path):
        """After a successful snapshot, the .tmp file must be gone."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        (agent_dir / "data.yaml").write_text("[]")
        snap_dir = tmp_path / "snapshots"

        with patch("mib.utils.snapshot._snapshots_dir", return_value=snap_dir):
            create_snapshot(agent_dir)

        tmp_files = list(snap_dir.glob("*.tmp"))
        assert tmp_files == [], f"leftover .tmp files: {tmp_files}"

    def test_no_partial_archive_on_failure(self, tmp_path):
        """If tarfile.open fails mid-write, no corrupt .tar.gz must remain."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        snap_dir = tmp_path / "snapshots"
        snap_dir.mkdir(parents=True)

        with patch("tarfile.open", side_effect=OSError("simulated write error")):
            with patch("mib.utils.snapshot._snapshots_dir", return_value=snap_dir):
                result = create_snapshot(agent_dir)

        assert result is None
        assert list(snap_dir.glob("*.tar.gz")) == []
        assert list(snap_dir.glob("*.tmp"))    == []

    def test_snapshot_is_readable_tarball(self, tmp_path):
        """The created archive must be openable with tarfile.open."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        (agent_dir / "knowledge.yaml").write_text("[]")
        snap_dir = tmp_path / "snapshots"

        with patch("mib.utils.snapshot._snapshots_dir", return_value=snap_dir):
            snap = create_snapshot(agent_dir)

        with tarfile.open(snap, "r:gz") as tf:
            members = tf.getnames()
        assert any("knowledge.yaml" in m for m in members)

    def test_prunes_old_snapshots(self, tmp_path):
        """After creating a new snapshot, at most RETENTION_COUNT archives remain."""
        from mib.utils.snapshot import RETENTION_COUNT
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()
        snap_dir = tmp_path / "snapshots"
        snap_dir.mkdir()

        # Pre-create RETENTION_COUNT + 2 dummy archives
        for i in range(RETENTION_COUNT + 2):
            d = (datetime.date.today() - datetime.timedelta(days=i + 1)).isoformat()
            (snap_dir / f"{d}.tar.gz").write_bytes(b"dummy")

        with patch("mib.utils.snapshot._snapshots_dir", return_value=snap_dir):
            create_snapshot(agent_dir)

        remaining = list(snap_dir.glob("*.tar.gz"))
        assert len(remaining) <= RETENTION_COUNT

    def test_returns_none_on_failure(self, tmp_path):
        """create_snapshot must return None (not raise) on any error."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        with patch("tarfile.open", side_effect=PermissionError("no write")):
            with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path / "snap"):
                result = create_snapshot(agent_dir)

        assert result is None

    def test_should_snapshot_true_when_no_previous(self, tmp_path):
        """should_snapshot is True when the snapshots dir is empty."""
        from mib.utils.snapshot import should_snapshot, _last_snapshot_date
        with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path):
            assert should_snapshot() is True

    def test_should_snapshot_false_when_recent(self, tmp_path):
        """should_snapshot is False if a snapshot exists from today."""
        from mib.utils.snapshot import should_snapshot
        today = datetime.date.today().isoformat()
        (tmp_path / f"{today}.tar.gz").write_bytes(b"x")
        with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path):
            assert should_snapshot() is False

    def test_should_snapshot_true_when_old(self, tmp_path):
        """should_snapshot is True if last snapshot is older than SNAPSHOT_INTERVAL_DAYS."""
        from mib.utils.snapshot import should_snapshot, SNAPSHOT_INTERVAL_DAYS
        old = (datetime.date.today() - datetime.timedelta(days=SNAPSHOT_INTERVAL_DAYS + 1)).isoformat()
        (tmp_path / f"{old}.tar.gz").write_bytes(b"x")
        with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path):
            assert should_snapshot() is True

    def test_last_snapshot_date_none_when_dir_missing(self, tmp_path):
        """_last_snapshot_date returns None if the snapshots dir does not exist."""
        from mib.utils.snapshot import _last_snapshot_date
        missing = tmp_path / "nonexistent"
        with patch("mib.utils.snapshot._snapshots_dir", return_value=missing):
            assert _last_snapshot_date() is None

    def test_last_snapshot_date_skips_invalid_names(self, tmp_path):
        """_last_snapshot_date must skip files whose stem is not a valid ISO date."""
        from mib.utils.snapshot import _last_snapshot_date
        (tmp_path / "not-a-date.tar.gz").write_bytes(b"x")
        today = datetime.date.today().isoformat()
        (tmp_path / f"{today}.tar.gz").write_bytes(b"x")
        with patch("mib.utils.snapshot._snapshots_dir", return_value=tmp_path):
            result = _last_snapshot_date()
        assert result == datetime.date.today()

    def test_maybe_snapshot_async_skips_when_recent(self, tmp_path):
        """maybe_snapshot_async must not spawn a thread when should_snapshot() is False."""
        from mib.utils.snapshot import maybe_snapshot_async
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        with patch("mib.utils.snapshot.should_snapshot", return_value=False):
            with patch("threading.Thread") as mock_thread:
                maybe_snapshot_async(agent_dir)
                mock_thread.assert_not_called()

    def test_maybe_snapshot_async_spawns_thread_when_due(self, tmp_path):
        """maybe_snapshot_async must start a daemon thread when should_snapshot() is True."""
        from mib.utils.snapshot import maybe_snapshot_async
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        threads_started = []
        original_start = threading.Thread.start

        def track_start(self):
            threads_started.append(self)
            # Don't actually start to avoid side effects in test
        with patch("mib.utils.snapshot.should_snapshot", return_value=True):
            with patch.object(threading.Thread, "start", track_start):
                maybe_snapshot_async(agent_dir)

        assert len(threads_started) == 1
        assert threads_started[0].daemon is True
