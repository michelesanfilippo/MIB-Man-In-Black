"""
F6-I1 — Negative space / supersession tests.

AC (from appunti-MIB-subtasks.md F6-I1-T6):
  ingest "uses Java 8" → ingest "migrated from Java 8 to 21"
  → archive Java 8 + active Java 21 with supersedes reference
"""
from __future__ import annotations
import tempfile
from pathlib import Path

import pytest

from mib.core.models import MemoryEntry, MemoryType, Event, SignalType
from mib.memory.store import MemoryStore
from tests.conftest import make_entry, make_event


# ── helpers ───────────────────────────────────────────────────────────────────

def _store() -> MemoryStore:
    return MemoryStore(Path(tempfile.mkdtemp()))


def _migration_event(
    content: str,
    supersedes_hints: list[str],
    mem_type: MemoryType = MemoryType.KNOWLEDGE,
) -> Event:
    ev = make_event("ev-migration", mem_type, content)
    return ev.model_copy(update={
        "polarity": "positive",
        "supersedes_hints": supersedes_hints,
    })


# ── T1 / T2 — model fields present with correct defaults ─────────────────────

class TestPolarityAndSupersedesFields:
    def test_default_polarity_is_positive(self):
        e = make_entry("e1", MemoryType.KNOWLEDGE, "uses Java 21")
        assert e.polarity == "positive"

    def test_default_supersedes_is_empty(self):
        e = make_entry("e2", MemoryType.KNOWLEDGE, "uses Java 21")
        assert e.supersedes == []

    def test_polarity_can_be_negative(self):
        e = make_entry("e3", MemoryType.KNOWLEDGE, "does not use Java 8")
        e = e.model_copy(update={"polarity": "negative"})
        assert e.polarity == "negative"

    def test_event_supersedes_hints_default_empty(self):
        ev = make_event("ev1", MemoryType.KNOWLEDGE, "uses Java 21")
        assert ev.supersedes_hints == []

    def test_event_supersedes_hints_populated(self):
        ev = make_event("ev1", MemoryType.KNOWLEDGE, "uses Java 21")
        ev = ev.model_copy(update={"supersedes_hints": ["Java 8"]})
        assert ev.supersedes_hints == ["Java 8"]


# ── T3 — resolver archives superseded entry on ingest ────────────────────────

class TestSupersedesResolver:
    def test_java8_archived_when_java21_ingested(self):
        store = _store()
        # Pre-load Java 8 entry
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        # Ingest migration event
        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],
        )
        store.ingest_events([ev])

        # Java 8 must be gone from active
        active_contents = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]
        assert not any("Java 8" in c for c in active_contents), \
            f"Java 8 still active: {active_contents}"

    def test_java21_is_active_after_ingest(self):
        store = _store()
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],
        )
        store.ingest_events([ev])

        active_contents = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]
        assert any("Java 21" in c for c in active_contents), \
            f"Java 21 not found in active: {active_contents}"

    def test_superseded_entry_archived_with_superseded_reason(self):
        from mib.core.models import ArchiveReason
        store = _store()
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],
        )
        store.ingest_events([ev])

        archived = store.all_archived()
        java8_archived = [a for a in archived if "Java 8" in a.content]
        assert java8_archived, "Java 8 not found in archive"
        assert java8_archived[0].reason == ArchiveReason.SUPERSEDED

    def test_new_entry_carries_supersedes_id(self):
        store = _store()
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],
        )
        store.ingest_events([ev])

        active = store.by_type(MemoryType.KNOWLEDGE)
        java21 = next((e for e in active if "Java 21" in e.content), None)
        assert java21 is not None
        assert "kno-java8" in java21.supersedes

    def test_no_supersedes_hints_leaves_old_entry_active(self):
        store = _store()
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = make_event("ev-plain", MemoryType.KNOWLEDGE, "user uses Java 21 in production")
        store.ingest_events([ev])

        active_contents = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]
        # Both should be active — no hints means no archival
        assert any("Java 8" in c for c in active_contents)
        assert any("Java 21" in c for c in active_contents)

    def test_hint_that_matches_nothing_does_not_error(self):
        store = _store()
        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],  # nothing in store to match
        )
        store.ingest_events([ev])  # must not raise
        active = store.by_type(MemoryType.KNOWLEDGE)
        assert any("Java 21" in e.content for e in active)

    def test_spring_boot_migration(self):
        store = _store()
        old = make_entry(
            "kno-sb2", MemoryType.KNOWLEDGE,
            "project uses Spring Boot 2.0",
        )
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = _migration_event(
            "project uses Spring Boot 3.5",
            supersedes_hints=["Spring Boot 2"],
        )
        store.ingest_events([ev])

        active_contents = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]
        assert not any("Spring Boot 2" in c for c in active_contents)
        assert any("Spring Boot 3" in c for c in active_contents)


# ── T5 — context injection shows MIGRATED FROM ───────────────────────────────

class TestNegativeSpaceInjection:
    def test_injection_shows_migrated_from_when_supersedes_set(self):
        store = _store()
        # Simulate Java 8 archived with original_id referenced by Java 21
        old = make_entry("kno-java8", MemoryType.KNOWLEDGE, "user uses Java 8 in production")
        store.save_entries(MemoryType.KNOWLEDGE, [old])

        ev = _migration_event(
            "user uses Java 21 in production",
            supersedes_hints=["Java 8"],
        )
        store.ingest_events([ev])

        injection = store.build_context_injection()
        assert "MIGRATED FROM" in injection
        assert "Java 21" in injection

    def test_injection_plain_entry_no_migrated_label(self):
        store = _store()
        e = make_entry("kno-plain", MemoryType.KNOWLEDGE, "user knows Python", confidence=0.90)
        store.save_entries(MemoryType.KNOWLEDGE, [e])

        injection = store.build_context_injection()
        assert "MIGRATED FROM" not in injection
        assert "Python" in injection
