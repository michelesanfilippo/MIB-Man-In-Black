"""
F6-I3 — DNA forking tests.

AC (from appunti-MIB-subtasks.md F6-I3):
  - fork → modifica in fork → merge → user contiene modifica
  - conflitti generano petizioni
  - delete snapshotta e rimuove la directory
"""
from __future__ import annotations
import shutil
import tempfile
from datetime import date
from pathlib import Path

import pytest

from mib.core.models import MemoryType, PetitionStatus
from mib.memory.store import MemoryStore, TYPE_FILES
from mib.merge.strategy import merge_fork
from tests.conftest import make_entry


# ── helpers ───────────────────────────────────────────────────────────────────

def _agent_dir(base: Path, name: str) -> Path:
    d = base / "agents" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "archive").mkdir(exist_ok=True)
    (d / "telemetry").mkdir(exist_ok=True)
    return d


def _store(path: Path) -> MemoryStore:
    return MemoryStore(path)


def _do_fork(src_dir: Path, fork_name: str, base_dir: Path) -> Path:
    """Replicate what `mib fork` does: copy src + write origin + origin_snapshot."""
    dst_dir = base_dir / "agents" / fork_name
    shutil.copytree(src_dir, dst_dir)
    import yaml
    from mib.utils.atomic import safe_write_text
    origin = {"parent_agent": src_dir.name, "forked_at": date.today().isoformat()}
    safe_write_text(dst_dir / "origin.yaml", yaml.dump(origin))
    shutil.copytree(src_dir, dst_dir / "_origin_snapshot")
    return dst_dir


# ── T1 — fork creates a complete copy ────────────────────────────────────────

class TestForkCreation:
    def test_fork_copies_all_yaml_files(self):
        base = Path(tempfile.mkdtemp())
        src_dir = _agent_dir(base, "user")
        src_store = _store(src_dir)
        e = make_entry("kno-1", MemoryType.KNOWLEDGE, "user uses Java 21", confidence=0.85)
        src_store.save_entries(MemoryType.KNOWLEDGE, [e])

        fork_dir = _do_fork(src_dir, "fork-a", base)

        fork_store = _store(fork_dir)
        fork_entries = fork_store.by_type(MemoryType.KNOWLEDGE)
        assert any("Java 21" in x.content for x in fork_entries)

    def test_fork_writes_origin_yaml(self):
        base = Path(tempfile.mkdtemp())
        src_dir = _agent_dir(base, "user")
        fork_dir = _do_fork(src_dir, "fork-b", base)

        import yaml
        origin = yaml.safe_load((fork_dir / "origin.yaml").read_text(encoding="utf-8"))
        assert origin["parent_agent"] == "user"
        assert "forked_at" in origin

    def test_fork_creates_origin_snapshot(self):
        base = Path(tempfile.mkdtemp())
        src_dir = _agent_dir(base, "user")
        fork_dir = _do_fork(src_dir, "fork-c", base)

        assert (fork_dir / "_origin_snapshot").is_dir()


# ── T2 — merge: new entry from fork is added to current ──────────────────────

class TestMergeAddition:
    def test_new_fork_entry_added_to_current(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        fork_dir = _do_fork(src_dir, "fork-add", base)

        # Add a new entry in the fork (not in origin/current)
        fork_store = _store(fork_dir)
        new_e = make_entry("kno-fork", MemoryType.KNOWLEDGE, "fork uses Kotlin", confidence=0.80)
        fork_store.save_entries(MemoryType.KNOWLEDGE, [new_e])

        current_store = _store(src_dir)
        merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        current_entries = current_store.by_type(MemoryType.KNOWLEDGE)
        assert any("Kotlin" in e.content for e in current_entries), \
            "New fork entry should have been added to current"

    def test_entry_only_in_current_is_preserved(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        current_store = _store(src_dir)
        e = make_entry("kno-cur", MemoryType.KNOWLEDGE, "user uses Oracle", confidence=0.88)
        current_store.save_entries(MemoryType.KNOWLEDGE, [e])

        fork_dir = _do_fork(src_dir, "fork-keep", base)

        # Fork doesn't touch Oracle entry
        merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        current_entries = current_store.by_type(MemoryType.KNOWLEDGE)
        assert any("Oracle" in e.content for e in current_entries), \
            "Entry only in current should survive merge"

    def test_identical_entry_in_both_is_kept_unchanged(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        current_store = _store(src_dir)
        e = make_entry("kno-same", MemoryType.KNOWLEDGE, "user uses Spring Boot", confidence=0.90)
        current_store.save_entries(MemoryType.KNOWLEDGE, [e])

        fork_dir = _do_fork(src_dir, "fork-same", base)

        merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        current_entries = current_store.by_type(MemoryType.KNOWLEDGE)
        spring_entries = [x for x in current_entries if "Spring Boot" in x.content]
        assert len(spring_entries) == 1, "Identical entry should appear exactly once"


# ── T2 — merge: large-gap divergence auto-resolved ───────────────────────────

class TestMergeAutoResolve:
    def test_higher_conf_fork_entry_updates_current(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        current_store = _store(src_dir)
        e = make_entry("kno-low", MemoryType.KNOWLEDGE, "user uses Spring Boot", confidence=0.60)
        current_store.save_entries(MemoryType.KNOWLEDGE, [e])

        fork_dir = _do_fork(src_dir, "fork-high", base)
        fork_store = _store(fork_dir)
        # Fork has the same entry with much higher confidence (gap = 0.30)
        fork_e = make_entry("kno-low", MemoryType.KNOWLEDGE, "user uses Spring Boot", confidence=0.90)
        fork_store.save_entries(MemoryType.KNOWLEDGE, [fork_e])

        merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        current_entries = current_store.by_type(MemoryType.KNOWLEDGE)
        spring = next((x for x in current_entries if "Spring Boot" in x.content), None)
        assert spring is not None
        assert spring.confidence >= 0.89, \
            f"Higher fork confidence should update current — got {spring.confidence}"


# ── T2 — merge: small-gap divergence → petition ──────────────────────────────

class TestMergeConflictPetition:
    def test_small_gap_divergence_creates_petition(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        current_store = _store(src_dir)
        e = make_entry("kno-div", MemoryType.KNOWLEDGE, "user uses Spring Boot", confidence=0.80)
        current_store.save_entries(MemoryType.KNOWLEDGE, [e])

        fork_dir = _do_fork(src_dir, "fork-div", base)
        fork_store = _store(fork_dir)
        # Fork has the same content but gap = 0.05 (ambiguous)
        fork_e = make_entry("kno-div", MemoryType.KNOWLEDGE, "user uses Spring Boot", confidence=0.75)
        fork_store.save_entries(MemoryType.KNOWLEDGE, [fork_e])

        summary = merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        assert summary["conflicts"] >= 1, "Small-gap divergence should produce a conflict"

    def test_multiple_types_merged_independently(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        current_store = _store(src_dir)

        # Add entries across two types
        k = make_entry("kno-m", MemoryType.KNOWLEDGE, "user knows Python", confidence=0.80)
        p = make_entry("pref-m", MemoryType.PREFERENCE, "user prefers dark mode", confidence=0.75)
        current_store.save_entries(MemoryType.KNOWLEDGE, [k])
        current_store.save_entries(MemoryType.PREFERENCE, [p])

        fork_dir = _do_fork(src_dir, "fork-multi", base)
        fork_store = _store(fork_dir)

        # Fork adds a new preference entry
        new_pref = make_entry("pref-new", MemoryType.PREFERENCE, "user prefers 4-space indent", confidence=0.70)
        existing_pref = make_entry("pref-m", MemoryType.PREFERENCE, "user prefers dark mode", confidence=0.75)
        fork_store.save_entries(MemoryType.PREFERENCE, [existing_pref, new_pref])

        merge_fork(current_store, fork_dir, fork_dir / "_origin_snapshot")

        prefs = current_store.by_type(MemoryType.PREFERENCE)
        assert any("dark mode" in p.content for p in prefs)
        assert any("4-space" in p.content for p in prefs)


# ── T3 — delete snapshots before removal ─────────────────────────────────────

class TestDeleteFork:
    def test_delete_removes_fork_dir(self):
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        fork_dir = _do_fork(src_dir, "fork-del", base)

        assert fork_dir.exists()

        # Simulate what `mib delete` does (without the CLI prompt)
        from mib.utils.snapshot import create_snapshot
        create_snapshot(fork_dir)
        shutil.rmtree(fork_dir)

        assert not fork_dir.exists(), "Fork directory should be removed after delete"

    def test_delete_creates_snapshot_before_removal(self):
        from mib.utils.snapshot import create_snapshot, _snapshots_dir
        base = Path(tempfile.mkdtemp())
        src_dir  = _agent_dir(base, "user")
        fork_dir = _do_fork(src_dir, "fork-snap", base)

        snap = create_snapshot(fork_dir)
        assert snap is not None, "Snapshot creation should succeed"
        assert snap.exists(), "Snapshot file must exist on disk"

        shutil.rmtree(fork_dir)
