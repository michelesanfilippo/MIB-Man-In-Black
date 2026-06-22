"""
Shared fixtures and helpers for MIB benchmark suite.

Benchmarks live in benchmarks/ and are separate from unit tests (tests/).
Run with:
    pytest benchmarks/ -v
    pytest benchmarks/ -v -s          # shows score tables
    pytest benchmarks/ -k temporal    # single benchmark
"""
from __future__ import annotations
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest

from mib.core.engine import MIB
from mib.core.models import (
    Event, MemoryEntry, MemoryType, SignalType,
)
from mib.memory.store import MemoryStore


# ── Factory helpers ───────────────────────────────────────────────────────────

def make_store(path: Path | None = None) -> MemoryStore:
    p = path or Path(tempfile.mkdtemp())
    return MemoryStore(p)


def make_mib(path: Path | None = None) -> MIB:
    p = path or Path(tempfile.mkdtemp())
    return MIB(agent="bench", base_dir=p, llm_client=None)


def make_entry(
    eid: str,
    mem_type: MemoryType,
    content: str,
    confidence: float = 0.80,
    days_ago: int = 0,
    promotion_level_since: int = 0,
) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today - timedelta(days=days_ago),
        last_reinforced=today - timedelta(days=days_ago),
        promotion_level_since=promotion_level_since,
    )


def make_event(
    eid: str,
    mem_type: MemoryType,
    content: str,
    signal: SignalType = SignalType.KNOWLEDGE_SIGNAL,
    confidence: float = 0.80,
    session_id: str = "bench-session",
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


def age_entries(store: MemoryStore, mem_type: MemoryType, days: int) -> None:
    """Shift last_reinforced backwards by `days` to simulate passage of time."""
    entries = store.by_type(mem_type)
    for e in entries:
        e.last_reinforced = e.last_reinforced - timedelta(days=days)
    store.save_entries(mem_type, entries)


# ── Score reporter ────────────────────────────────────────────────────────────

def report(title: str, metrics: dict[str, float]) -> None:
    """Print a benchmark result table to stdout (ASCII-safe for Windows cp1252)."""
    width = max(len(k) for k in metrics) + 2
    sep = "-" * 50
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    for k, v in metrics.items():
        bar_len = int(v * 30) if 0.0 <= v <= 1.0 else 0
        bar = "#" * bar_len + "." * (30 - bar_len) if 0.0 <= v <= 1.0 else ""
        val_str = f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"  {k:<{width}} {val_str}  {bar}")
    print(f"{sep}\n")
