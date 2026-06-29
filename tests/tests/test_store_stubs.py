"""
Tests for the three previously-stub MemoryStore methods:
  - conflict_sweep()
  - resolve_shadow_holds()
  - recent_archival_stats()
"""
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from mib.core.models import (
    MemoryEntry, MemoryType, SignalType, ArchivedEntry, ArchiveReason,
    ConflictRef, ConflictResolution,
)
from mib.memory.store import MemoryStore, _entries_conflict


# ── Helpers ───────────────────────────────────────────────────────────────────

def _store() -> tuple[MemoryStore, Path]:
    d = tempfile.mkdtemp()
    p = Path(d)
    return MemoryStore(p), p


def _entry(
    eid: str,
    mem_type: MemoryType,
    content: str,
    confidence: float = 0.80,
    days_old: int = 0,
) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today - timedelta(days=days_old),
        last_reinforced=today,
    )


# ── _entries_conflict heuristic ───────────────────────────────────────────────

def test_conflict_negation_flip():
    a = _entry("k1", MemoryType.KNOWLEDGE, "project uses PostgreSQL for persistence")
    b = _entry("k2", MemoryType.KNOWLEDGE, "project does not use PostgreSQL")
    assert _entries_conflict(a, b) is True


def test_conflict_exclusive_tech():
    a = _entry("k1", MemoryType.KNOWLEDGE, "frontend uses React")
    b = _entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular")
    assert _entries_conflict(a, b) is True


def test_no_conflict_unrelated():
    a = _entry("k1", MemoryType.KNOWLEDGE, "project uses IBM MQ for messaging")
    b = _entry("k2", MemoryType.KNOWLEDGE, "team prefers short sprint cycles")
    assert _entries_conflict(a, b) is False


def test_no_conflict_same_tech():
    a = _entry("k1", MemoryType.KNOWLEDGE, "we use React for the frontend")
    b = _entry("k2", MemoryType.KNOWLEDGE, "React is the frontend framework")
    assert _entries_conflict(a, b) is False


def test_no_conflict_already_flagged():
    a = _entry("k1", MemoryType.KNOWLEDGE, "project uses PostgreSQL")
    b = _entry("k2", MemoryType.KNOWLEDGE, "project does not use PostgreSQL")
    # Pre-register conflict so detection skips it
    a.conflicts_with.append(ConflictRef(id="k2", content="...", conflict_type="heuristic"))
    assert _entries_conflict(a, b) is False


# ── conflict_sweep integration ────────────────────────────────────────────────

def test_conflict_sweep_detects_negation_conflict():
    store, _ = _store()
    a = _entry("k1", MemoryType.KNOWLEDGE, "project uses PostgreSQL")
    b = _entry("k2", MemoryType.KNOWLEDGE, "project does not use PostgreSQL")
    store.save_entries(MemoryType.KNOWLEDGE, [a, b])

    store.conflict_sweep()

    entries = store.by_type(MemoryType.KNOWLEDGE)
    ids = {e.id: e for e in entries}
    assert any(c.id == "k2" for c in ids["k1"].conflicts_with)
    assert any(c.id == "k1" for c in ids["k2"].conflicts_with)


def test_conflict_sweep_idempotent():
    """Running sweep twice should not add duplicate conflict refs."""
    store, _ = _store()
    a = _entry("k1", MemoryType.KNOWLEDGE, "frontend uses React")
    b = _entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular")
    store.save_entries(MemoryType.KNOWLEDGE, [a, b])

    store.conflict_sweep()
    store.conflict_sweep()

    entries = store.by_type(MemoryType.KNOWLEDGE)
    ids = {e.id: e for e in entries}
    k1_conflicts = [c for c in ids["k1"].conflicts_with if c.id == "k2"]
    assert len(k1_conflicts) == 1  # not doubled


def test_conflict_sweep_no_false_positive():
    store, _ = _store()
    entries = [
        _entry("k1", MemoryType.KNOWLEDGE, "project uses IBM MQ for async"),
        _entry("k2", MemoryType.KNOWLEDGE, "Spring Boot is the backend framework"),
        _entry("k3", MemoryType.KNOWLEDGE, "team follows two-week sprints"),
    ]
    store.save_entries(MemoryType.KNOWLEDGE, entries)

    store.conflict_sweep()

    reloaded = store.by_type(MemoryType.KNOWLEDGE)
    for e in reloaded:
        assert e.conflicts_with == [], f"Unexpected conflict on {e.id}"


# ── resolve_shadow_holds ──────────────────────────────────────────────────────

def _write_archived_shadow(store: MemoryStore, original_id: str, mem_type: str, referenced_by_active: bool = False):
    """Write a shadow_hold archived entry to the store's archive."""
    archive_dir = store.path / "archive"
    fname = archive_dir / f"{date.today().strftime('%Y-%m')}.yaml"
    entry_dict = {
        "id": f"arch-{original_id}",
        "original_id": original_id,
        "type": mem_type,
        "content": f"shadow entry {original_id}",
        "archived_at": date.today().isoformat(),
        "reason": "low_confidence",
        "ttl_days": None,
        "expires_at": None,
        "shadow_hold": True,
        "original_entry": None,
    }
    existing = yaml.safe_load(fname.read_text()) if fname.exists() else []
    existing = existing or []
    existing.append(entry_dict)
    fname.write_text(yaml.dump(existing, allow_unicode=True, sort_keys=False))

    if referenced_by_active:
        # Add an active entry that has original_id in its sources
        active = _entry(f"active-{original_id}", MemoryType.KNOWLEDGE, f"derived from {original_id}")
        active.sources = [original_id]
        current = store.by_type(MemoryType.KNOWLEDGE)
        store.save_entries(MemoryType.KNOWLEDGE, current + [active])


def _write_learn_log(store: MemoryStore, n_sessions: int):
    """Write n_sessions entries to the learn log so sessions_since_... returns them."""
    path = store.path / "telemetry" / "learn_log.yaml"
    log = [{"session": (date.today() - timedelta(days=i)).isoformat()} for i in range(n_sessions)]
    path.write_text(yaml.dump(log, allow_unicode=True, sort_keys=False))


def test_resolve_shadow_holds_not_referenced():
    store, _ = _store()
    _write_learn_log(store, 6)  # 6 sessions elapsed — above SHADOW_HOLD_WINDOW=5
    _write_archived_shadow(store, "orig-001", "knowledge", referenced_by_active=False)

    outcomes = store.resolve_shadow_holds()

    assert len(outcomes) == 1
    assert outcomes[0]["id"] == "orig-001"
    assert outcomes[0]["was_referenced"] is False


def test_resolve_shadow_holds_referenced():
    store, _ = _store()
    _write_learn_log(store, 6)
    _write_archived_shadow(store, "orig-002", "knowledge", referenced_by_active=True)

    outcomes = store.resolve_shadow_holds()

    assert any(o["id"] == "orig-002" and o["was_referenced"] is True for o in outcomes)


def test_resolve_shadow_holds_too_early():
    """If fewer than 5 sessions have elapsed, return nothing."""
    store, _ = _store()
    _write_learn_log(store, 3)  # only 3 sessions
    _write_archived_shadow(store, "orig-003", "knowledge")

    outcomes = store.resolve_shadow_holds()
    assert outcomes == []


def test_resolve_shadow_holds_clears_flag():
    """After resolution, shadow_hold flag should be False in the archive file."""
    store, _ = _store()
    _write_learn_log(store, 6)
    _write_archived_shadow(store, "orig-004", "knowledge")

    store.resolve_shadow_holds()

    # Re-read archive and verify flag cleared
    archive_dir = store.path / "archive"
    for f in archive_dir.glob("*.yaml"):
        raw = yaml.safe_load(f.read_text()) or []
        for item in raw:
            if item.get("original_id") == "orig-004":
                assert item.get("shadow_hold") is False


# ── recent_archival_stats ─────────────────────────────────────────────────────

def _write_archive_entry(store: MemoryStore, mem_type: str, created_days_ago: int, archived_days_ago: int = 0):
    archive_dir = store.path / "archive"
    fname = archive_dir / f"{date.today().strftime('%Y-%m')}.yaml"
    today = date.today()
    entry_dict = {
        "id": f"arch-{mem_type}-{created_days_ago}",
        "original_id": f"orig-{mem_type}-{created_days_ago}",
        "type": mem_type,
        "content": f"archived {mem_type} entry",
        "archived_at": (today - timedelta(days=archived_days_ago)).isoformat(),
        "reason": "low_confidence",
        "ttl_days": None,
        "expires_at": None,
        "shadow_hold": False,
        "original_entry": {
            "created_at": (today - timedelta(days=created_days_ago)).isoformat(),
        },
    }
    existing = yaml.safe_load(fname.read_text()) if fname.exists() else []
    existing = existing or []
    existing.append(entry_dict)
    fname.write_text(yaml.dump(existing, allow_unicode=True, sort_keys=False))


def test_recent_archival_stats_high_early_ratio():
    store, _ = _store()
    # 3 entries archived within 5 days of creation (early) + 1 late
    for i in range(3):
        _write_archive_entry(store, "knowledge", created_days_ago=10, archived_days_ago=5)
    _write_archive_entry(store, "knowledge", created_days_ago=60, archived_days_ago=0)

    stats = store.recent_archival_stats()

    assert "knowledge" in stats
    ratio = stats["knowledge"]["early_archive_ratio"]
    assert ratio >= 0.70  # 3/4


def test_recent_archival_stats_zero_early():
    store, _ = _store()
    # 3 entries archived after 30+ days (not early)
    for i in range(3):
        _write_archive_entry(store, "preference", created_days_ago=60, archived_days_ago=0)

    stats = store.recent_archival_stats()

    if "preference" in stats:
        assert stats["preference"]["early_archive_ratio"] == 0.0


def test_recent_archival_stats_empty_archive():
    store, _ = _store()
    stats = store.recent_archival_stats()
    assert stats == {}
