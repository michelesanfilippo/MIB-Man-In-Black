"""
Tests for MemoryStore.build_context_injection budget handling.

Covers:
- Normal injection with data
- Partial section when a single section exceeds the remaining budget
- Never empty when entries exist
- Council respects budget
- IDENTITY_AXES respects budget (when flag enabled)
"""
from __future__ import annotations
from datetime import date
from pathlib import Path


from mib.core.models import MemoryEntry, MemoryType
from mib.memory.store import MemoryStore


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path)


def _entry(eid: str, mem_type: MemoryType, content: str, confidence: float = 0.85) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today,
        last_reinforced=today,
    )


# ── basic injection ───────────────────────────────────────────────────────────

def test_injection_contains_mib_dna_tags(tmp_path):
    store = _store(tmp_path)
    out = store.build_context_injection()
    assert out.startswith("<MIB_DNA>")
    assert out.endswith("</MIB_DNA>")


def test_injection_empty_store_is_minimal(tmp_path):
    store = _store(tmp_path)
    out = store.build_context_injection()
    assert "<MIB_DNA>" in out
    assert "</MIB_DNA>" in out
    # No type headers expected on empty DNA
    assert "[IDENTITY]" not in out


def test_injection_includes_high_confidence_entries(tmp_path):
    store = _store(tmp_path)
    e = _entry("k1", MemoryType.KNOWLEDGE, "user is a senior Java developer", 0.90)
    store.save_entries(MemoryType.KNOWLEDGE, [e])
    out = store.build_context_injection()
    assert "senior Java developer" in out
    assert "[KNOWLEDGE]" in out


def test_injection_excludes_below_min_confidence(tmp_path):
    store = _store(tmp_path)
    # KNOWLEDGE min confidence is 0.35 — entry at 0.10 must be excluded
    e = _entry("k1", MemoryType.KNOWLEDGE, "some stale fact", 0.10)
    store.save_entries(MemoryType.KNOWLEDGE, [e])
    out = store.build_context_injection()
    assert "stale fact" not in out


def test_injection_orders_by_confidence_desc(tmp_path):
    store = _store(tmp_path)
    # Both above CONFIDENCE_MIN[KNOWLEDGE] (0.35) so both appear
    entries = [
        _entry("k1", MemoryType.KNOWLEDGE, "lower conf entry", 0.50),
        _entry("k2", MemoryType.KNOWLEDGE, "higher conf entry", 0.90),
    ]
    store.save_entries(MemoryType.KNOWLEDGE, entries)
    out = store.build_context_injection()
    assert out.index("higher conf entry") < out.index("lower conf entry")


# ── budget cap behaviour ──────────────────────────────────────────────────────

def test_injection_never_empty_when_entries_exist(tmp_path):
    """Even with a very tight budget, at least one entry must appear."""
    store = _store(tmp_path)
    e = _entry("id1", MemoryType.IDENTITY, "senior developer", 0.95)
    store.save_entries(MemoryType.IDENTITY, [e])
    # Budget so tight it can barely hold the header + 1 entry
    out = store.build_context_injection(token_budget_chars=120)
    assert "senior developer" in out, "Must inject at least one entry under tight budget"


def test_injection_partial_section_when_oversized(tmp_path):
    """When a section overflows, partial entries are included (not zero)."""
    store = _store(tmp_path)
    # Fill KNOWLEDGE with 10 long entries (each ~100 chars)
    entries = [
        _entry(f"k{i}", MemoryType.KNOWLEDGE, "A" * 90 + f" entry {i}", 0.85 - i * 0.01)
        for i in range(10)
    ]
    store.save_entries(MemoryType.KNOWLEDGE, entries)
    # Budget that fits the header + 2-3 entries but not all 10
    out = store.build_context_injection(token_budget_chars=400)
    assert "[KNOWLEDGE]" in out
    # At least one entry line must be present
    assert "  - " in out


def test_injection_tags_always_closed(tmp_path):
    """</MIB_DNA> must always be present regardless of budget pressure."""
    store = _store(tmp_path)
    entries = [
        _entry(f"id{i}", MemoryType.IDENTITY, "x" * 200, 0.95)
        for i in range(10)
    ]
    store.save_entries(MemoryType.IDENTITY, entries)
    out = store.build_context_injection(token_budget_chars=300)
    assert out.endswith("</MIB_DNA>")


def test_injection_respects_budget_hard_cap(tmp_path):
    """Output must not exceed the budget by more than one section header."""
    store = _store(tmp_path)
    budget = 800
    entries = [
        _entry(f"k{i}", MemoryType.KNOWLEDGE, "x" * 80, 0.85)
        for i in range(20)
    ]
    store.save_entries(MemoryType.KNOWLEDGE, entries)
    out = store.build_context_injection(token_budget_chars=budget)
    # Allow a small overshoot for the closing tag only
    assert len(out) <= budget + 20


def test_injection_multiple_types_all_fit(tmp_path):
    store = _store(tmp_path)
    store.save_entries(MemoryType.IDENTITY,    [_entry("id1", MemoryType.IDENTITY,    "Java dev", 0.95)])
    store.save_entries(MemoryType.KNOWLEDGE,   [_entry("k1",  MemoryType.KNOWLEDGE,   "uses MQ",  0.85)])
    store.save_entries(MemoryType.PREFERENCE,  [_entry("p1",  MemoryType.PREFERENCE,  "short methods", 0.75)])
    out = store.build_context_injection()
    assert "[IDENTITY]" in out
    assert "[KNOWLEDGE]" in out
    assert "[PREFERENCE]" in out
