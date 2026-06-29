"""Basic smoke tests for models and scoring."""
import pytest
from datetime import date
from mib.core.models import MemoryEntry, MemoryType, TriggerScore, DECAY_RATES


def make_entry(mem_type=MemoryType.KNOWLEDGE, confidence=0.8) -> MemoryEntry:
    return MemoryEntry(
        id="k-0001",
        type=mem_type,
        content="test entry",
        confidence=confidence,
        created_at=date.today(),
        last_reinforced=date.today(),
    )


def test_entry_creation():
    e = make_entry()
    assert e.confidence == 0.8
    assert e.type == MemoryType.KNOWLEDGE
    assert not e.protected


def test_decay_rates_defined_for_all_types():
    for mem_type in MemoryType:
        assert mem_type in DECAY_RATES


def test_trigger_score_defaults():
    score = TriggerScore()
    assert score.total == 0.0
    assert not score.should_fire


def test_entry_confidence_bounds():
    with pytest.raises(Exception):
        MemoryEntry(
            id="bad",
            type=MemoryType.GOAL,
            content="x",
            confidence=1.5,   # > 1.0 — should fail validation
            created_at=date.today(),
            last_reinforced=date.today(),
        )
