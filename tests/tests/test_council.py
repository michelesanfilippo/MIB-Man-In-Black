"""
F6-I2 — MIB Council (petitions) tests.

AC (from appunti-MIB-subtasks.md F6-I2-T7):
  - Two entries with conflict gap=0.05 → petition created
  - `resolve A` → entry B archived, petition marked RESOLVED
"""
from __future__ import annotations
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest

from mib.core.models import (
    ArchiveReason, MemoryEntry, MemoryType, PetitionStatus,
)
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from tests.conftest import make_entry, make_conflicted_pair


# ── helpers ───────────────────────────────────────────────────────────────────

def _store() -> MemoryStore:
    return MemoryStore(Path(tempfile.mkdtemp()))


# ── T1 — Petition model ───────────────────────────────────────────────────────

class TestPetitionModel:
    def test_default_status_is_pending(self):
        from mib.core.models import Petition
        p = Petition(
            id="pet-abc123",
            entries=["e1", "e2"],
            entry_contents=["content A", "content B"],
            created_at=date.today(),
        )
        assert p.status == PetitionStatus.PENDING

    def test_sessions_open_defaults_to_zero(self):
        from mib.core.models import Petition
        p = Petition(
            id="pet-abc123",
            entries=["e1", "e2"],
            entry_contents=["A", "B"],
            created_at=date.today(),
        )
        assert p.sessions_open == 0

    def test_resolved_fields_are_none_by_default(self):
        from mib.core.models import Petition
        p = Petition(
            id="pet-x",
            entries=["e1", "e2"],
            entry_contents=["A", "B"],
            created_at=date.today(),
        )
        assert p.resolution is None
        assert p.resolved_at is None


# ── T2 — Neuralyzer creates petition for small-gap conflicts ─────────────────

class TestNeuralyzatorPetition:
    def test_small_gap_creates_petition_not_archive(self):
        store = _store()
        # gap = 0.05 → both stay active, petition created
        a, b = make_conflicted_pair(
            store, MemoryType.KNOWLEDGE,
            "user uses React",
            "user uses Angular",
            conf_a=0.80, conf_b=0.75,
        )
        nz = Neuralyzer(store)
        result = nz.run(dry_run=False)

        # Neither entry archived
        active_ids = {e.id for e in store.all_active()}
        assert a.id in active_ids, "Entry A should still be active"
        assert b.id in active_ids, "Entry B should still be active"

        # One petition created
        assert store.pending_petitions_count() == 1

    def test_large_gap_archives_loser_no_petition(self):
        store = _store()
        # gap = 0.90 - 0.70 = 0.20 → auto-archive lower-conf entry, no petition
        a, b = make_conflicted_pair(
            store, MemoryType.KNOWLEDGE,
            "user uses React",
            "user uses Angular",
            conf_a=0.90, conf_b=0.70,
        )
        nz = Neuralyzer(store)
        nz.run(dry_run=False)

        assert store.pending_petitions_count() == 0

    def test_petition_is_idempotent(self):
        store = _store()
        a, b = make_conflicted_pair(
            store, MemoryType.KNOWLEDGE,
            "user uses React",
            "user uses Angular",
            conf_a=0.80, conf_b=0.75,
        )
        nz = Neuralyzer(store)
        nz.run(dry_run=False)
        nz.run(dry_run=False)  # second run must not double the petition

        assert store.pending_petitions_count() == 1


# ── T3 — persistence ─────────────────────────────────────────────────────────

class TestPetitionPersistence:
    def test_load_save_round_trip(self):
        from mib.core.models import Petition
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "content A")
        b = make_entry("e2", MemoryType.KNOWLEDGE, "content B")
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])

        petition = store.add_petition(a, b)
        loaded = store.load_petitions()
        assert len(loaded) == 1
        assert loaded[0].id == petition.id
        assert loaded[0].status == PetitionStatus.PENDING

    def test_pending_petitions_count(self):
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "A")
        b = make_entry("e2", MemoryType.KNOWLEDGE, "B")
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        assert store.pending_petitions_count() == 0
        store.add_petition(a, b)
        assert store.pending_petitions_count() == 1


# ── T4 — context injection [MIB_COUNCIL] ────────────────────────────────────

class TestCouncilInjection:
    def test_pending_petition_appears_in_injection(self):
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "user uses React", confidence=0.90)
        b = make_entry("e2", MemoryType.KNOWLEDGE, "user uses Angular", confidence=0.90)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        store.add_petition(a, b)

        injection = store.build_context_injection()
        assert "[MIB_COUNCIL]" in injection
        assert "pet-" in injection

    def test_no_pending_petition_no_council_block(self):
        store = _store()
        e = make_entry("e1", MemoryType.KNOWLEDGE, "user uses React", confidence=0.90)
        store.save_entries(MemoryType.KNOWLEDGE, [e])

        injection = store.build_context_injection()
        assert "[MIB_COUNCIL]" not in injection

    def test_council_capped_at_3(self):
        store = _store()
        entries = [
            make_entry(f"e{i}", MemoryType.KNOWLEDGE, f"content {i}", confidence=0.80)
            for i in range(6)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)
        # Create 4 petitions
        for i in range(0, 8, 2):
            a = entries[i % len(entries)]
            b = entries[(i + 1) % len(entries)]
            # Give them distinct IDs to avoid idempotency collision
            a = a.model_copy(update={"id": f"a{i}"})
            b = b.model_copy(update={"id": f"b{i}"})
            store.add_petition(a, b)

        injection = store.build_context_injection()
        # At most 3 council lines (each starts with "  - pet-")
        council_lines = [l for l in injection.splitlines() if l.strip().startswith("- pet-")]
        assert len(council_lines) <= 3


# ── T5 — resolve command logic ────────────────────────────────────────────────

class TestResolveOutcomes:
    def _setup_pair(self):
        store = _store()
        a = make_entry("e-aaa", MemoryType.KNOWLEDGE, "user uses React", confidence=0.80)
        b = make_entry("e-bbb", MemoryType.KNOWLEDGE, "user uses Angular", confidence=0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        petition = store.add_petition(a, b)
        return store, petition, a, b

    def test_resolve_a_archives_b(self):
        store, pet, a, b = self._setup_pair()
        ok = store.resolve_petition(pet.id, "a")
        assert ok
        active_ids = {e.id for e in store.all_active()}
        assert a.id in active_ids
        assert b.id not in active_ids
        archived_ids = {ar.original_id for ar in store.all_archived()}
        assert b.id in archived_ids

    def test_resolve_b_archives_a(self):
        store, pet, a, b = self._setup_pair()
        store.resolve_petition(pet.id, "b")
        active_ids = {e.id for e in store.all_active()}
        assert b.id in active_ids
        assert a.id not in active_ids

    def test_resolve_neither_archives_both(self):
        store, pet, a, b = self._setup_pair()
        store.resolve_petition(pet.id, "neither")
        active_ids = {e.id for e in store.all_active()}
        assert a.id not in active_ids
        assert b.id not in active_ids

    def test_resolve_both_keeps_both(self):
        store, pet, a, b = self._setup_pair()
        store.resolve_petition(pet.id, "both")
        active_ids = {e.id for e in store.all_active()}
        assert a.id in active_ids
        assert b.id in active_ids

    def test_petition_marked_resolved_after_resolve(self):
        store, pet, a, b = self._setup_pair()
        store.resolve_petition(pet.id, "a")
        petitions = store.load_petitions()
        resolved = next(p for p in petitions if p.id == pet.id)
        assert resolved.status == PetitionStatus.RESOLVED
        assert resolved.resolution == "a"
        assert resolved.resolved_at == date.today()

    def test_resolve_unknown_id_returns_false(self):
        store = _store()
        assert store.resolve_petition("pet-nonexistent", "a") is False


# ── T6 — expiry ───────────────────────────────────────────────────────────────

class TestPetitionExpiry:
    def test_petition_expires_after_ttl_sessions(self):
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "user uses React", confidence=0.80)
        b = make_entry("e2", MemoryType.KNOWLEDGE, "user uses Angular", confidence=0.75)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        store.add_petition(a, b)

        # Advance past TTL (10 sessions)
        for _ in range(10):
            store.expire_old_petitions()

        petitions = store.load_petitions()
        assert petitions[0].status == PetitionStatus.EXPIRED

    def test_petition_not_expired_before_ttl(self):
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "user uses React", confidence=0.80)
        b = make_entry("e2", MemoryType.KNOWLEDGE, "user uses Angular", confidence=0.75)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        store.add_petition(a, b)

        for _ in range(5):  # only 5 of 10
            store.expire_old_petitions()

        petitions = store.load_petitions()
        assert petitions[0].status == PetitionStatus.PENDING

    def test_expired_petition_auto_resolves_lower_conf(self):
        store = _store()
        a = make_entry("e1", MemoryType.KNOWLEDGE, "user uses React", confidence=0.90)
        b = make_entry("e2", MemoryType.KNOWLEDGE, "user uses Angular", confidence=0.70)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        store.add_petition(a, b)

        for _ in range(10):
            store.expire_old_petitions()

        # Lower-conf entry (b, 0.70) should be archived
        archived_ids = {ar.original_id for ar in store.all_archived()}
        assert b.id in archived_ids
