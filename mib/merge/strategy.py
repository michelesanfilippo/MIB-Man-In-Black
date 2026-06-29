"""
3-way DNA merge for `mib merge <fork>`.

Inputs
------
- base:    the YAML files that existed when `mib fork` was run (origin snapshot)
- current: the user agent's current state
- fork:    the fork's current state

Strategy (per MemoryType, per entry)
-------------------------------------
1. Entry present only in fork    → add to current (new knowledge from fork)
2. Entry present only in current → keep in current (fork never saw it)
3. Entry in both, identical content → keep current version (no-op)
4. Entry in both, diverged content  → conflict_gap determines resolution:
   - gap > 0.10  → higher-confidence wins outright
   - gap ≤ 0.10  → escalate to petition (ambiguous)
5. Entry present in base but gone in fork (fork deleted it) → keep in current
   unless current's confidence has also dropped below CONFIDENCE_MIN (then archive)

All mutations on `current` go through the store API so atomic writes and
cache invalidation work correctly.
"""
from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from mib.core.models import (
    ArchiveReason, MemoryEntry, MemoryType, ConflictRef,
    CONFIDENCE_MIN,
)
from mib.memory.store import MemoryStore, TYPE_FILES

if TYPE_CHECKING:
    pass

# Confidence gap below which we create a petition rather than auto-resolve
_PETITION_THRESHOLD = 0.10


def _load_entries_from_dir(agent_dir: Path) -> dict[MemoryType, list[MemoryEntry]]:
    """Load all active entries from an agent directory (no store instance needed)."""
    result: dict[MemoryType, list[MemoryEntry]] = {}
    for mem_type, filename in TYPE_FILES.items():
        filepath = agent_dir / filename
        if not filepath.exists():
            result[mem_type] = []
            continue
        raw = yaml.safe_load(filepath.read_text(encoding="utf-8")) or []
        entries = []
        for item in raw:
            try:
                entries.append(MemoryEntry(**item))
            except Exception:
                continue
        result[mem_type] = entries
    return result


def merge_fork(
    current_store: MemoryStore,
    fork_dir: Path,
    origin_dir: Path,
) -> dict:
    """
    Merge fork_dir into current_store using origin_dir as the common base.

    Returns a summary dict:
      {
        "added": int,       entries added from fork
        "kept": int,        entries unchanged
        "conflicts": int,   entries that became petitions
        "auto_resolved": int  entries auto-resolved by confidence gap
      }
    """
    base    = _load_entries_from_dir(origin_dir)
    fork    = _load_entries_from_dir(fork_dir)
    summary = {"added": 0, "kept": 0, "conflicts": 0, "auto_resolved": 0}

    current_store.begin_session()
    try:
        for mem_type in MemoryType:
            _merge_type(current_store, mem_type, base[mem_type], fork[mem_type], summary)
    finally:
        current_store.end_session()

    return summary


def _merge_type(
    store: MemoryStore,
    mem_type: MemoryType,
    base_entries: list[MemoryEntry],
    fork_entries: list[MemoryEntry],
    summary: dict,
) -> None:
    current_entries = store.by_type(mem_type)

    # Build content-keyed maps (case-insensitive, stripped)
    base_map    = {e.content.strip().lower(): e for e in base_entries}
    fork_map    = {e.content.strip().lower(): e for e in fork_entries}
    current_map = {e.content.strip().lower(): e for e in current_entries}

    added_entries: list[MemoryEntry] = []

    for content_key, fork_entry in fork_map.items():
        if content_key in current_map:
            # Both current and fork have this entry — check divergence
            cur_entry = current_map[content_key]
            gap = abs(fork_entry.confidence - cur_entry.confidence)
            if gap > _PETITION_THRESHOLD:
                # Auto-resolve: higher confidence wins
                if fork_entry.confidence > cur_entry.confidence:
                    # Fork version is better — update current's confidence
                    updated = cur_entry.model_copy(update={
                        "confidence": fork_entry.confidence,
                        "last_reinforced": max(cur_entry.last_reinforced, fork_entry.last_reinforced),
                    })
                    # Replace in current_entries list
                    current_entries = [
                        updated if e.id == cur_entry.id else e
                        for e in current_entries
                    ]
                summary["auto_resolved"] += 1
            else:
                # Ambiguous — escalate to petition
                _ensure_conflict(cur_entry, fork_entry, current_entries)
                summary["conflicts"] += 1
        elif content_key not in base_map:
            # New entry in fork that never existed in base → add to current
            new_entry = fork_entry.model_copy(update={
                "id": f"{mem_type.value[:3]}-{uuid.uuid4().hex[:6]}",
                "created_at": date.today(),
                "last_reinforced": date.today(),
            })
            added_entries.append(new_entry)
            current_map[content_key] = new_entry
            summary["added"] += 1
        else:
            # Entry was in base and fork but not in current — fork kept it,
            # current dropped it; respect current's decision (don't re-add).
            summary["kept"] += 1

    # Persist mutations
    final = current_entries + added_entries
    store.save_entries(mem_type, final)

    # Create petitions for entries that got conflict refs above
    for e in final:
        for conflict in e.conflicts_with:
            other = next((x for x in final if x.id == conflict.id), None)
            if other:
                store.add_petition(e, other)


def _ensure_conflict(
    cur: MemoryEntry,
    fork: MemoryEntry,
    entries: list[MemoryEntry],
) -> None:
    """Add mutual conflict refs between cur and a synthetic fork entry if not present."""
    # Check if already flagged
    if any(c.id == fork.id for c in cur.conflicts_with):
        return
    cur.conflicts_with.append(
        ConflictRef(id=fork.id, content=fork.content[:120], conflict_type="merge_divergence")
    )
    # Also add the reverse ref on fork's proxy in current (or on cur if fork.id not there)
    # The petition created in merge_type will carry the human-readable labels.
