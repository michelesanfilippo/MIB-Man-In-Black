"""
Shared fixtures and helpers for all MIB unit tests.
"""
from __future__ import annotations
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mib.core.engine import MIB
from mib.core.models import (
    ConflictRef, Event, MemoryEntry, MemoryType, SignalType,
)
from mib.memory.store import MemoryStore


# ── Isolate error log from real ~/.mib/mib_error.log ─────────────────────────

@pytest.fixture(autouse=True)
def _isolate_error_log(tmp_path):
    """Redirect mib_error.log writes to a per-test temp file."""
    fake_log = tmp_path / "mib_error.log"
    with patch("mib.utils.logging._LOG_PATH", fake_log):
        yield


# ── Store / engine fixtures ───────────────────────────────────────────────────

@pytest.fixture
def tmp_store() -> MemoryStore:
    return MemoryStore(Path(tempfile.mkdtemp()))


@pytest.fixture
def tmp_mib(tmp_store) -> MIB:
    return MIB(agent="test", base_dir=tmp_store.path.parent, llm_client=None)


# ── Entry / event factories ───────────────────────────────────────────────────

def make_entry(
    eid: str,
    mem_type: MemoryType,
    content: str,
    confidence: float = 0.80,
    days_old: int = 0,
    promotion_level_since: int = 0,
) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today - timedelta(days=days_old),
        last_reinforced=today - timedelta(days=days_old),
        promotion_level_since=promotion_level_since,
    )


def make_event(
    eid: str,
    mem_type: MemoryType,
    content: str,
    signal: SignalType = SignalType.KNOWLEDGE_SIGNAL,
    confidence: float = 0.75,
    session_id: str = "s-test",
    days_ago: int = 0,
) -> Event:
    d = date.today() - timedelta(days=days_ago)
    return Event(
        event_id=eid,
        session_id=session_id,
        session_date=d,
        turn=1,
        speaker="user",
        raw_excerpt=content[:80],
        signal_type=signal,
        candidate_type=mem_type,
        candidate_content=content,
        candidate_confidence=confidence,
        privacy_cleared=True,
    )


def make_conflicted_pair(
    store: MemoryStore,
    mem_type: MemoryType,
    content_a: str,
    content_b: str,
    conf_a: float = 0.88,
    conf_b: float = 0.82,
    id_prefix: str = "x",
) -> tuple[MemoryEntry, MemoryEntry]:
    a = make_entry(f"{id_prefix}-a", mem_type, content_a, conf_a)
    b = make_entry(f"{id_prefix}-b", mem_type, content_b, conf_b)
    a.conflicts_with = [ConflictRef(id=b.id, content=b.content, conflict_type="heuristic")]
    b.conflicts_with = [ConflictRef(id=a.id, content=a.content, conflict_type="heuristic")]
    store.save_entries(mem_type, [a, b])
    return a, b


# ── LLM mock factories ────────────────────────────────────────────────────────

def null_llm() -> MagicMock:
    """LLM mock that returns empty list for everything."""
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = "[]"
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    return llm


def llm_returning(payload) -> MagicMock:
    """LLM mock that returns the given payload as JSON on every call."""
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = json.dumps(payload)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    return llm
