"""
MemoryStore — persistence layer for the DNA YAML files.

All reads/writes go through here. The rest of MIB is pure logic.
This is the only module that touches the filesystem.
"""
from __future__ import annotations
import math
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import yaml

from mib.utils.atomic import safe_write_text
from mib.config import load_config as _load_config
from mib.conflict.detector import get_detector
from mib.core.models import (
    MemoryEntry, ArchivedEntry, MemoryType, ArchiveReason,
    DECAY_RATES, ARCHIVE_TTL, CONFIDENCE_MIN, ConflictRef,
    Petition, PetitionStatus,
)

# Files per type
TYPE_FILES: dict[MemoryType, str] = {
    MemoryType.IDENTITY:    "identity.yaml",
    MemoryType.VALUE:       "values.yaml",
    MemoryType.CONSTRAINT:  "constraints.yaml",
    MemoryType.PATTERN:     "patterns.yaml",
    MemoryType.FACT:        "facts.yaml",
    MemoryType.KNOWLEDGE:   "knowledge.yaml",
    MemoryType.PREFERENCE:  "preferences.yaml",
    MemoryType.GOAL:        "goals.yaml",
}

TELEMETRY_DIR = "telemetry"
ARCHIVE_DIR = "archive"


class MemoryStore:
    """
    Reads and writes typed YAML files for a single agent's DNA.

    Session cache
    -------------
    Call `begin_session()` before a multi-step pipeline (e.g. session_end) and
    `end_session()` after.  Between those two calls `by_type()` and `all_active()`
    serve results from an in-memory dict, and `save_entries()` updates both disk
    and the cache.  This cuts the number of YAML reads from O(steps × 8) to 8.

    Outside a session context the store is stateless: every call hits disk.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / ARCHIVE_DIR).mkdir(exist_ok=True)
        (self.path / TELEMETRY_DIR).mkdir(exist_ok=True)
        # Per-session in-memory cache — None means "no active session"
        self._cache: Optional[dict[MemoryType, list[MemoryEntry]]] = None
        # Types mutated during the session that need a single deferred disk flush
        self._deferred_types: set[MemoryType] = set()
        # Petitions cached for the duration of the session
        self._petitions_cache: Optional[list[Petition]] = None
        # Auto-migrate legacy YAML files on first access
        try:
            from mib.migrations import migrate_agent_dir
            migrate_agent_dir(self.path)
        except Exception:
            pass

    # ── Session cache control ─────────────────────────────────────────────────

    def begin_session(self) -> None:
        """Pre-load all active entries into memory. Call once before a pipeline."""
        self._cache = {}
        self._deferred_types = set()
        self._petitions_cache = None
        for mem_type in MemoryType:
            self._cache[mem_type] = self._load_type_from_disk(mem_type)

    def end_session(self) -> None:
        """Flush deferred writes to disk, then discard the in-memory caches."""
        self._flush_deferred()
        self._cache = None
        self._deferred_types = set()
        self._petitions_cache = None

    def _flush_deferred(self) -> None:
        """Write all dirty types to disk in one pass. No-op outside a session."""
        if self._cache is None or not self._deferred_types:
            return
        for mem_type in self._deferred_types:
            entries = self._cache[mem_type]
            filepath = self.path / TYPE_FILES[mem_type]
            data = [e.model_dump(mode="json") for e in entries]
            safe_write_text(filepath, yaml.dump(data, allow_unicode=True, sort_keys=False))
        self._deferred_types = set()

    def _load_type_from_disk(self, mem_type: MemoryType) -> list[MemoryEntry]:
        filepath = self.path / TYPE_FILES[mem_type]
        if not filepath.exists():
            return []
        raw = yaml.safe_load(filepath.read_text(encoding="utf-8")) or []
        result = []
        for item in raw:
            try:
                result.append(MemoryEntry(**item))
            except Exception:
                continue
        return result

    # ── Read ──────────────────────────────────────────────────────────────────

    def all_active(self) -> list[MemoryEntry]:
        if self._cache is not None:
            return [e for entries in self._cache.values() for e in entries]
        entries = []
        for mem_type in MemoryType:
            entries.extend(self._load_type_from_disk(mem_type))
        return entries

    def get(self, entry_id: str) -> Optional[MemoryEntry]:
        for e in self.all_active():
            if e.id == entry_id:
                return e
        return None

    def by_type(self, mem_type: MemoryType) -> list[MemoryEntry]:
        if self._cache is not None:
            # Return a shallow copy so callers can mutate without corrupting cache
            return list(self._cache[mem_type])
        return self._load_type_from_disk(mem_type)

    # ── Write ─────────────────────────────────────────────────────────────────

    def save_entries(self, mem_type: MemoryType, entries: list[MemoryEntry]) -> None:
        if self._cache is not None:
            # Inside a session: update cache and mark dirty — flush deferred to end_session()
            self._cache[mem_type] = list(entries)
            self._deferred_types.add(mem_type)
        else:
            # Outside a session: write through immediately (stateless path)
            filepath = self.path / TYPE_FILES[mem_type]
            data = [e.model_dump(mode="json") for e in entries]
            safe_write_text(filepath, yaml.dump(data, allow_unicode=True, sort_keys=False))

    def archive_entry(self, entry: MemoryEntry, reason: ArchiveReason) -> None:
        today = date.today()
        ttl = ARCHIVE_TTL[entry.type]
        expires = (today + timedelta(days=ttl)) if ttl else None

        archived = ArchivedEntry(
            id=f"arch-{uuid.uuid4().hex[:8]}",
            original_id=entry.id,
            type=entry.type,
            content=entry.content,
            archived_at=today,
            reason=reason,
            ttl_days=ttl,
            expires_at=expires,
            recall_triggers=self._extract_triggers(entry.content),
            shadow_hold=entry.shadow_hold,
            original_entry=entry,
        )
        archive_file = self.path / ARCHIVE_DIR / f"{today.strftime('%Y-%m')}.yaml"
        existing = yaml.safe_load(archive_file.read_text(encoding="utf-8")) if archive_file.exists() else []
        existing = existing or []
        existing.append(archived.model_dump(mode="json"))
        safe_write_text(archive_file, yaml.dump(existing, allow_unicode=True, sort_keys=False))

        # Remove from active
        current = self.by_type(entry.type)
        updated = [e for e in current if e.id != entry.id]
        self.save_entries(entry.type, updated)

        # Clean up stale conflict refs pointing to the now-archived entry
        self._remove_conflict_refs(entry.id)

    def promote_entry(self, entry: MemoryEntry, to_type: MemoryType) -> None:
        # Remove from current type
        current = self.by_type(entry.type)
        updated = [e for e in current if e.id != entry.id]
        self.save_entries(entry.type, updated)

        # Add to new type
        entry.type = to_type
        entry.promotion_level_since = 0
        target = self.by_type(to_type)
        target.append(entry)
        self.save_entries(to_type, target)

    def mark_shadow_hold(self, entry_id: str) -> None:
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            for e in entries:
                if e.id == entry_id:
                    e.shadow_hold = True
                    self.save_entries(mem_type, entries)
                    return

    def protect_entry(self, entry_id: str, protected_by: str, reason: str, since: date) -> None:
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            for e in entries:
                if e.id == entry_id:
                    e.protected = True
                    e.protected_by = protected_by
                    e.protected_reason = reason
                    e.protected_since = since
                    self.save_entries(mem_type, entries)
                    return

    # ── Decay ─────────────────────────────────────────────────────────────────

    def apply_decay(self) -> None:
        """Apply exponential decay to all active entries based on days since last reinforcement."""
        today = date.today()
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            lam = DECAY_RATES[mem_type]
            if lam == 0:
                continue
            for e in entries:
                delta_days = (today - e.last_reinforced).days
                e.confidence = max(0.0, e.confidence * math.exp(-lam * delta_days))
            self.save_entries(mem_type, entries)

    def apply_reinforcements(self, buffer: dict[str, float]) -> None:
        """Apply buffered reinforcement bonuses from the session."""
        if not buffer:
            return
        today = date.today()
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            changed = False
            for e in entries:
                if e.id in buffer:
                    e.confidence = min(1.0, e.confidence + buffer[e.id])
                    e.last_reinforced = today
                    changed = True
            if changed:
                self.save_entries(mem_type, entries)

    # ── Conflict sweep ────────────────────────────────────────────────────────

    def conflict_sweep(self) -> None:
        """
        Heuristic conflict detection pass across all active entries.

        Two entries conflict when they share a key subject token and make
        contradictory claims — detected by negation markers or mutually
        exclusive technology mentions.

        This is intentionally conservative: only flags high-signal cases.
        False positives here degrade coherence score and block promotions,
        so it is better to miss a conflict than to invent one.
        """
        all_entries = self.all_active()
        if len(all_entries) < 2:
            return

        # Group entries by type — cross-type conflicts are rare and noisy
        by_type: dict[MemoryType, list[MemoryEntry]] = {}
        for e in all_entries:
            by_type.setdefault(e.type, []).append(e)

        updated_types: set[MemoryType] = set()

        # Use the configured detector (heuristic or embedding-based)
        detector = get_detector()

        for mem_type, entries in by_type.items():
            if len(entries) < 2:
                continue
            for i, a in enumerate(entries):
                for b in entries[i + 1:]:
                    if detector.conflicts(a, b):
                        _add_conflict(a, b)
                        _add_conflict(b, a)
                        updated_types.add(mem_type)

        for mem_type in updated_types:
            self.save_entries(mem_type, by_type[mem_type])

    # ── Promotions ────────────────────────────────────────────────────────────

    def evaluate_promotions(self) -> None:
        """
        Increment promotion_level_since for active entries.
        Entries created in this very session (ingested_session == current count)
        are skipped — they should start at 0 after their first session_end, not 1.
        """
        current_session = self._total_sessions_logged()
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            if not entries:
                continue  # skip write when nothing to update
            changed = False
            for e in entries:
                if e.ingested_session is not None and e.ingested_session >= current_session:
                    continue  # created this session — do not increment yet
                e.promotion_level_since += 1
                changed = True
            if changed:
                self.save_entries(mem_type, entries)

    # ── Archive / recall ──────────────────────────────────────────────────────

    def cleanup_expired_archive(self) -> None:
        today = date.today()
        archive_dir = self.path / ARCHIVE_DIR
        for archive_file in archive_dir.glob("*.yaml"):
            entries = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            kept = []
            for item in entries:
                expires = item.get("expires_at")
                if expires and date.fromisoformat(str(expires)) < today:
                    continue  # expired, drop
                kept.append(item)
            if len(kept) != len(entries):
                safe_write_text(archive_file, yaml.dump(kept, allow_unicode=True, sort_keys=False))

    def active_recall(self, topic: str) -> list[ArchivedEntry]:
        """Keyword match on recall_triggers against topic. Used as fallback."""
        if not topic:
            return []
        topic_words = set(topic.lower().split())
        recalled = []
        today = date.today()
        for archive_file in (self.path / ARCHIVE_DIR).glob("*.yaml"):
            entries = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            for item in entries:
                expires = item.get("expires_at")
                if expires and date.fromisoformat(str(expires)) < today:
                    continue
                triggers = set(t.lower() for t in item.get("recall_triggers", []))
                if triggers & topic_words:
                    try:
                        recalled.append(ArchivedEntry(**item))
                    except Exception:
                        continue
        return recalled[:5]  # cap injections

    def all_archived(self) -> list[ArchivedEntry]:
        """Return all non-expired archived entries."""
        today = date.today()
        result = []
        for archive_file in (self.path / ARCHIVE_DIR).glob("*.yaml"):
            entries = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            for item in entries:
                expires = item.get("expires_at")
                if expires and date.fromisoformat(str(expires)) < today:
                    continue
                try:
                    result.append(ArchivedEntry(**item))
                except Exception:
                    continue
        return result

    def archive_count(self) -> int:
        count = 0
        for f in (self.path / ARCHIVE_DIR).glob("*.yaml"):
            entries = yaml.safe_load(f.read_text(encoding="utf-8")) or []
            count += len(entries)
        return count

    # ── Context injection ─────────────────────────────────────────────────────

    # Injection order: stable identity first, volatile goals last.
    # The LLM weights earlier context more heavily — put what matters most first.
    _INJECTION_ORDER = [
        MemoryType.IDENTITY,
        MemoryType.VALUE,
        MemoryType.CONSTRAINT,
        MemoryType.PATTERN,
        MemoryType.FACT,
        MemoryType.KNOWLEDGE,
        MemoryType.PREFERENCE,
        MemoryType.GOAL,
    ]

    # Max entries per type in the injected context — keeps the DNA lean
    _INJECTION_CAP: dict[MemoryType, int] = {
        MemoryType.IDENTITY:    5,
        MemoryType.VALUE:       4,
        MemoryType.CONSTRAINT:  6,
        MemoryType.PATTERN:     6,
        MemoryType.FACT:        6,
        MemoryType.KNOWLEDGE:   10,
        MemoryType.PREFERENCE:  8,
        MemoryType.GOAL:        4,
    }

    # Approximate chars per line — used for token budget enforcement
    _CHARS_PER_LINE = 100
    # Default soft token budget for the injected DNA (~1500 tokens ≈ 6000 chars)
    TOKEN_BUDGET_CHARS = 6000

    def build_context_injection(self, token_budget_chars: int = TOKEN_BUDGET_CHARS) -> str:
        """
        Build the DNA string for context injection at SessionStart.

        Entries are ordered by type hierarchy (identity → goals) and sorted
        by confidence within each type. A token budget cap prevents the DNA
        from bloating the context window. Confidence is included so the LLM
        can calibrate how much weight to give each entry.

        If config.inject_identity_axes is True, an optional [IDENTITY_AXES]
        summary block is prepended (behind the token budget cap).
        """
        cfg = _load_config()

        lines = ["<MIB_DNA>"]
        chars_used = len("<MIB_DNA>\n</MIB_DNA>")

        # Optional: inject identity axes summary before entry list
        if cfg.inject_identity_axes:
            axes_lines = self._build_identity_axes_section()
            if axes_lines:
                axes_chars = sum(len(line) + 1 for line in axes_lines)
                if chars_used + axes_chars <= token_budget_chars:
                    lines.extend(axes_lines)
                    chars_used += axes_chars

        for mem_type in self._INJECTION_ORDER:
            entries = [e for e in self.by_type(mem_type) if e.confidence >= CONFIDENCE_MIN[mem_type]]
            if not entries:
                continue
            entries_sorted = sorted(entries, key=lambda x: -x.confidence)[:self._INJECTION_CAP[mem_type]]

            section_lines = [f"\n[{mem_type.value.upper()}]"]
            for e in entries_sorted:
                sessions_label = f", {e.promotion_level_since}s" if e.promotion_level_since > 0 else ""
                if e.supersedes:
                    # Resolve superseded content from archive for display
                    superseded_labels = self._superseded_labels(e.supersedes)
                    for label in superseded_labels[:3]:  # cap at 3 to avoid bloat
                        section_lines.append(f"  - MIGRATED FROM {label} → {e.content}  (conf:{e.confidence:.2f}{sessions_label})")
                    if not superseded_labels:
                        section_lines.append(f"  - {e.content}  (conf:{e.confidence:.2f}{sessions_label})")
                else:
                    section_lines.append(f"  - {e.content}  (conf:{e.confidence:.2f}{sessions_label})")

            section_chars = sum(len(line) + 1 for line in section_lines)
            if chars_used + section_chars > token_budget_chars:
                # Fit as many entry lines as the remaining budget allows so the
                # agent always gets at least the highest-confidence entries
                # rather than an empty injection when one section is oversized.
                available = token_budget_chars - chars_used
                partial: list[str] = [section_lines[0]]  # always include header
                used = len(section_lines[0]) + 1
                for entry_line in section_lines[1:]:
                    cost = len(entry_line) + 1
                    if used + cost > available:
                        break
                    partial.append(entry_line)
                    used += cost
                if len(partial) > 1:  # header + at least one entry
                    lines.extend(partial)
                    chars_used += used
                break

            lines.extend(section_lines)
            chars_used += section_chars

        # Optional: [MIB_COUNCIL] — pending petitions, cap 3
        council_lines = self._build_council_section()
        if council_lines:
            council_chars = sum(len(line) + 1 for line in council_lines)
            if chars_used + council_chars <= token_budget_chars:
                lines.extend(council_lines)

        lines.append("\n</MIB_DNA>")
        return "\n".join(lines)

    def _build_council_section(self) -> list[str]:
        """Build [MIB_COUNCIL] block from pending petitions (cap 3)."""
        petitions = self.load_petitions()
        pending = [p for p in petitions if p.status.value == "pending"][:3]
        if not pending:
            return []
        section = ["\n[MIB_COUNCIL]"]
        for p in pending:
            a = p.entry_contents[0] if len(p.entry_contents) > 0 else p.entries[0]
            b = p.entry_contents[1] if len(p.entry_contents) > 1 else p.entries[1]
            section.append(f'  - {p.id}: "{a}" vs "{b}" — ask the user which is correct')
        return section

    def _build_identity_axes_section(self) -> list[str]:
        """Build the [IDENTITY_AXES] section from identity_axes.yaml."""
        axes_path = self.path / "identity_axes.yaml"
        if not axes_path.exists():
            return []
        try:
            axes = yaml.safe_load(axes_path.read_text(encoding="utf-8")) or {}
        except Exception:
            return []
        if not axes:
            return []

        section = ["\n[IDENTITY_AXES]"]
        for axis_name, axis_data in axes.items():
            if not isinstance(axis_data, dict):
                continue
            content = axis_data.get("content", "")
            confidence = axis_data.get("confidence", 0.0)
            if content and float(confidence) >= 0.4:
                section.append(f"  - [{axis_name}] {content}  (conf:{float(confidence):.2f})")
        return section if len(section) > 1 else []

    def genome_snapshot(self) -> str:
        """Compact text fingerprint of the active DNA."""
        lines = []
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            if entries:
                top = sorted(entries, key=lambda x: -x.confidence)[:5]
                items = " · ".join(f'"{e.content}"' for e in top)
                lines.append(f"[{mem_type.value.upper():<12}] {items}")
        h = self.compute_health()
        c = self.compute_coherence()
        return f"H:{h}  C:{c}\n\n" + "\n".join(lines)

    # ── Telemetry / learn ────────────────────────────────────────────────────

    def load_trigger_weights(self) -> dict:
        path = self.path / TELEMETRY_DIR / "trigger_weights.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text()) or {}
        return {
            "growth_velocity": 0.30,
            "low_confidence_ratio": 0.25,
            "promotion_staleness": 0.20,
            "unresolved_conflicts": 0.15,
            "age_since_last_neuralyzation": 0.10,
        }

    def save_trigger_weights(self, weights: dict) -> None:
        path = self.path / TELEMETRY_DIR / "trigger_weights.yaml"
        safe_write_text(path, yaml.dump(weights))

    def load_decay_rates(self) -> dict:
        path = self.path / TELEMETRY_DIR / "decay_rates.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text()) or {}
        return {t.value: v for t, v in DECAY_RATES.items()}

    def save_decay_rates(self, rates: dict) -> None:
        path = self.path / TELEMETRY_DIR / "decay_rates.yaml"
        safe_write_text(path, yaml.dump(rates))

    def load_archival_thresholds(self) -> dict:
        path = self.path / TELEMETRY_DIR / "archival_thresholds.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text()) or {}
        return {t.value: CONFIDENCE_MIN[t] for t in MemoryType}

    def save_archival_thresholds(self, thresholds: dict) -> None:
        path = self.path / TELEMETRY_DIR / "archival_thresholds.yaml"
        safe_write_text(path, yaml.dump(thresholds))

    def append_learn_log(self, adjustments: list[dict]) -> None:
        path = self.path / TELEMETRY_DIR / "learn_log.yaml"
        existing = yaml.safe_load(path.read_text()) if path.exists() else []
        existing = existing or []
        existing.append({
            "session": date.today().isoformat(),
            "adjustments": adjustments,
        })
        safe_write_text(path, yaml.dump(existing, allow_unicode=True, sort_keys=False))

    def append_neuralyzation_marker(self) -> None:
        """Write a neuralyzation event to the learn log so the age counter resets."""
        path = self.path / TELEMETRY_DIR / "learn_log.yaml"
        existing = yaml.safe_load(path.read_text()) if path.exists() else []
        existing = existing or []
        existing.append({
            "session": date.today().isoformat(),
            "neuralyzation": True,
        })
        safe_write_text(path, yaml.dump(existing, allow_unicode=True, sort_keys=False))

    def append_shadow_seed(self, seed: int) -> None:
        """Persist the RNG seed used for shadow_hold sampling (for audit/replay)."""
        path = self.path / TELEMETRY_DIR / "shadow_seeds.yaml"
        existing = yaml.safe_load(path.read_text()) if path.exists() else []
        existing = existing or []
        existing.append({"session": date.today().isoformat(), "seed": seed})
        safe_write_text(path, yaml.dump(existing, allow_unicode=True, sort_keys=False))

    def append_session_count(self) -> None:
        """Append the current total active entry count to session_counts.yaml."""
        path = self.path / TELEMETRY_DIR / "session_counts.yaml"
        existing = yaml.safe_load(path.read_text()) if path.exists() else []
        existing = existing or []
        existing.append(len(self.all_active()))
        safe_write_text(path, yaml.dump(existing, allow_unicode=True, sort_keys=False))

    def _total_sessions_logged(self) -> int:
        """Total number of sessions recorded in the learn log."""
        path = self.path / TELEMETRY_DIR / "learn_log.yaml"
        if not path.exists():
            return 0
        log = yaml.safe_load(path.read_text()) or []
        return len(log)

    def sessions_since_last_neuralyzation(self) -> int:
        """
        Count log entries after the most recent neuralyzation marker.
        Returns 99 if no neuralyzation has ever run (signals: very stale).
        """
        path = self.path / TELEMETRY_DIR / "learn_log.yaml"
        if not path.exists():
            return 99
        log = yaml.safe_load(path.read_text()) or []
        # Walk backwards to find the last neuralyzation marker
        for i in range(len(log) - 1, -1, -1):
            if log[i].get("neuralyzation"):
                return len(log) - i - 1
        return 99

    def growth_velocity(self) -> float:
        """
        Moving average of entry delta per session over last 5 sessions,
        normalised against a p90 calibration value.

        The calibration value is stored in telemetry/growth_calibration.yaml
        and is computed from the full history of session deltas.  If no
        calibration exists, a conservative fallback of 10 entries/session is
        used (half the old hardcoded 20, more realistic for typical users).
        """
        path = self.path / TELEMETRY_DIR / "session_counts.yaml"
        if not path.exists():
            return 0.0
        counts = yaml.safe_load(path.read_text()) or []
        if len(counts) < 2:
            return 0.0
        recent = counts[-5:]
        deltas = [recent[i] - recent[i - 1] for i in range(1, len(recent))]
        avg = sum(deltas) / len(deltas)

        normaliser = self._load_growth_calibration()
        return max(0.0, min(1.0, avg / normaliser))

    def _load_growth_calibration(self) -> float:
        """Return the p90 delta value used to normalise growth_velocity."""
        cal_path = self.path / TELEMETRY_DIR / "growth_calibration.yaml"
        if cal_path.exists():
            try:
                data = yaml.safe_load(cal_path.read_text()) or {}
                return float(data.get("p90", 10.0)) or 10.0
            except Exception:
                pass
        return 10.0  # conservative fallback

    def recalibrate_growth(self) -> float:
        """
        Recompute the p90 normaliser from the full session_counts history
        and persist it.  Called automatically by mib_learn every 30 sessions.
        Returns the new p90 value.
        """
        path = self.path / TELEMETRY_DIR / "session_counts.yaml"
        if not path.exists():
            return 10.0
        counts = yaml.safe_load(path.read_text()) or []
        if len(counts) < 10:
            return 10.0  # not enough data yet
        deltas = sorted(abs(counts[i] - counts[i - 1]) for i in range(1, len(counts)))
        p90_idx = int(len(deltas) * 0.90)
        p90 = float(deltas[min(p90_idx, len(deltas) - 1)]) or 10.0
        cal_path = self.path / TELEMETRY_DIR / "growth_calibration.yaml"
        safe_write_text(cal_path, yaml.dump({"p90": p90}))
        return p90

    def resolve_shadow_holds(self) -> list[dict]:
        """
        Evaluate archived shadow_hold entries whose observation window has elapsed.

        An entry is eligible for resolution when it has been in the archive for
        at least SHADOW_HOLD_WINDOW sessions. Proxy for "was it referenced": we
        check whether any currently active entry has the archived entry's ID in
        its `sources` list (meaning it was used as a source for a new entry).

        Returns list of {id, type, was_referenced: bool} for each resolved entry,
        and marks them resolved in the archive by clearing shadow_hold.
        """
        SHADOW_HOLD_WINDOW = 5  # sessions to wait before evaluating

        sessions_elapsed = self._total_sessions_logged()
        if sessions_elapsed < SHADOW_HOLD_WINDOW:
            return []

        # Gather all source IDs referenced by active entries
        active_sources: set[str] = set()
        for e in self.all_active():
            active_sources.update(e.sources)

        outcomes: list[dict] = []
        archive_dir = self.path / ARCHIVE_DIR

        for archive_file in archive_dir.glob("*.yaml"):
            raw = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            changed = False
            for item in raw:
                if not item.get("shadow_hold"):
                    continue
                original_id = item.get("original_id", item.get("id", ""))
                was_referenced = original_id in active_sources
                outcomes.append({
                    "id": original_id,
                    "type": item.get("type", ""),
                    "was_referenced": was_referenced,
                })
                item["shadow_hold"] = False  # mark resolved
                changed = True

            if changed:
                safe_write_text(archive_file, yaml.dump(raw, allow_unicode=True, sort_keys=False))

        return outcomes

    def recent_archival_stats(self) -> dict:
        """
        Return early archival ratio per memory type, based on archive files from
        the last 5 months (a proxy for the last 5 Neuralyzation windows).

        "Early archival" = an entry was archived within EARLY_ARCHIVE_DAYS of
        creation, indicating it was created but decayed or conflicted quickly.

        Returns: {type_name: {"early_archive_ratio": float, "total": int}}
        """
        EARLY_ARCHIVE_DAYS = 21
        LOOKBACK_FILES = 5

        archive_dir = self.path / ARCHIVE_DIR
        archive_files = sorted(archive_dir.glob("*.yaml"), reverse=True)[:LOOKBACK_FILES]

        counts: dict[str, dict] = {}  # type → {early: int, total: int}

        for archive_file in archive_files:
            raw = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            for item in raw:
                type_name = item.get("type", "unknown")
                archived_at = item.get("archived_at")
                original = item.get("original_entry") or {}
                created_at = original.get("created_at") if original else None

                if type_name not in counts:
                    counts[type_name] = {"early": 0, "total": 0}
                counts[type_name]["total"] += 1

                if archived_at and created_at:
                    try:
                        delta = (
                            date.fromisoformat(str(archived_at))
                            - date.fromisoformat(str(created_at))
                        ).days
                        if delta <= EARLY_ARCHIVE_DAYS:
                            counts[type_name]["early"] += 1
                    except (ValueError, TypeError):
                        pass

        return {
            type_name: {
                "early_archive_ratio": (
                    c["early"] / c["total"] if c["total"] > 0 else 0.0
                ),
                "total": c["total"],
            }
            for type_name, c in counts.items()
        }

    def ingest_events(self, events, llm=None) -> None:
        """
        Write new MemoryEntry objects from a list of privacy-cleared Events.

        De-duplication strategy: if the active DNA already contains an entry
        with the same type AND content (case-insensitive, stripped), we skip
        the event and instead buffer a reinforcement for the existing entry.

        Events that failed privacy clearing (privacy_cleared=False) are dropped.
        """

        if not events:
            return

        # Build a lookup of existing entries per type for fast dedup
        existing_map: dict[MemoryType, dict[str, MemoryEntry]] = {}
        for mem_type in MemoryType:
            existing_map[mem_type] = {
                e.content.strip().lower(): e
                for e in self.by_type(mem_type)
            }

        new_by_type: dict[MemoryType, list[MemoryEntry]] = {t: [] for t in MemoryType}
        reinforce_buffer: dict[str, float] = {}

        for ev in events:
            if not ev.privacy_cleared:
                continue

            mem_type = ev.candidate_type
            content_key = ev.candidate_content.strip().lower()

            # Exact-key dedup: reinforce the existing entry instead of duplicating
            if content_key in existing_map[mem_type]:
                existing = existing_map[mem_type][content_key]
                reinforce_buffer[existing.id] = reinforce_buffer.get(existing.id, 0.0) + 0.05
                continue

            superseded_ids = self._resolve_supersedes(ev, existing_map)

            entry = MemoryEntry(
                id=f"{mem_type.value[:3]}-{uuid.uuid4().hex[:6]}",
                type=mem_type,
                content=ev.candidate_content,
                confidence=ev.candidate_confidence,
                created_at=ev.session_date,
                last_reinforced=ev.session_date,
                sources=[ev.event_id],
                ingested_session=self._total_sessions_logged(),
                polarity=ev.polarity,
                supersedes=superseded_ids,
            )
            new_by_type[mem_type].append(entry)
            # Add to local map so intra-session dedup works too
            existing_map[mem_type][content_key] = entry

        # Collect superseded IDs before persisting new entries so we can
        # archive them after the new entries are in place.
        superseded_to_archive: list[tuple[MemoryEntry, MemoryType]] = []
        for mem_type, new_entries in new_by_type.items():
            for new_e in new_entries:
                for sid in new_e.supersedes:
                    for existing_e in list(existing_map.get(mem_type, {}).values()):
                        if existing_e.id == sid and existing_e.id not in [
                            x.id for x, _ in superseded_to_archive
                        ]:
                            superseded_to_archive.append((existing_e, mem_type))

        # Persist new entries, respecting MAX_ACTIVE cap per type
        from mib.core.models import MAX_ACTIVE
        for mem_type, new_entries in new_by_type.items():
            if not new_entries:
                continue
            current = self.by_type(mem_type)
            combined = current + new_entries
            cap = MAX_ACTIVE[mem_type]
            if len(combined) > cap:
                # Keep highest-confidence entries within cap
                combined = sorted(combined, key=lambda e: -e.confidence)[:cap]
            self.save_entries(mem_type, combined)

        # Archive superseded entries now that new entries are persisted
        for old_entry, _ in superseded_to_archive:
            self.archive_entry(old_entry, ArchiveReason.SUPERSEDED)

        # Apply intra-session reinforcements for duplicate events
        if reinforce_buffer:
            self.apply_reinforcements(reinforce_buffer)

    def session_diff(self) -> dict:
        path = self.path / TELEMETRY_DIR / "last_diff.yaml"
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text()) or {}

    def save_session_diff(self, plan: dict) -> None:
        path = self.path / TELEMETRY_DIR / "last_diff.yaml"
        safe_write_text(path, yaml.dump(plan, allow_unicode=True, sort_keys=False))

    def provenance(self, entry_id: str) -> dict:
        entry = self.get(entry_id)
        if not entry:
            return {}
        return entry.model_dump(mode="json")

    def update_identity_axes(self, axes: dict) -> None:
        path = self.path / "identity_axes.yaml"
        safe_write_text(path, yaml.dump(axes, allow_unicode=True, sort_keys=False))

    # ── Petitions (MIB Council) ───────────────────────────────────────────────

    _PETITIONS_FILE = "petitions.yaml"
    _PETITION_TTL_SESSIONS = 10  # auto-expire after N sessions unresolved

    def load_petitions(self) -> list[Petition]:
        if self._petitions_cache is not None:
            return list(self._petitions_cache)
        path = self.path / TELEMETRY_DIR / self._PETITIONS_FILE
        if not path.exists():
            result: list[Petition] = []
        else:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
            result = []
            for item in raw:
                try:
                    result.append(Petition(**item))
                except Exception:
                    continue
        if self._cache is not None:
            self._petitions_cache = list(result)
        return result

    def save_petitions(self, petitions: list[Petition]) -> None:
        path = self.path / TELEMETRY_DIR / self._PETITIONS_FILE
        data = [p.model_dump(mode="json") for p in petitions]
        safe_write_text(path, yaml.dump(data, allow_unicode=True, sort_keys=False))
        if self._cache is not None:
            self._petitions_cache = list(petitions)

    def add_petition(self, entry_a: MemoryEntry, entry_b: MemoryEntry) -> Petition:
        """Create a new PENDING petition for two conflicting entries."""
        import uuid
        petitions = self.load_petitions()
        # Idempotent: don't create a duplicate for the same pair
        for p in petitions:
            if p.status == PetitionStatus.PENDING:
                pair = set(p.entries)
                if pair == {entry_a.id, entry_b.id}:
                    return p
        petition = Petition(
            id=f"pet-{uuid.uuid4().hex[:6]}",
            entries=[entry_a.id, entry_b.id],
            entry_contents=[entry_a.content[:80], entry_b.content[:80]],
            created_at=date.today(),
        )
        petitions.append(petition)
        self.save_petitions(petitions)
        return petition

    def pending_petitions_count(self) -> int:
        return sum(1 for p in self.load_petitions() if p.status == PetitionStatus.PENDING)

    def expire_old_petitions(self) -> list[str]:
        """
        Increment sessions_open on all pending petitions.
        Petitions that reach _PETITION_TTL_SESSIONS fall back to auto-resolve
        (high-conf wins) and are marked EXPIRED.
        Returns list of expired petition IDs.
        """
        petitions = self.load_petitions()
        expired_ids: list[str] = []
        changed = False
        for p in petitions:
            if p.status != PetitionStatus.PENDING:
                continue
            p.sessions_open += 1
            if p.sessions_open >= self._PETITION_TTL_SESSIONS:
                p.status = PetitionStatus.EXPIRED
                p.resolution = "auto"
                p.resolved_at = date.today()
                expired_ids.append(p.id)
                # Auto-resolve: keep highest-confidence entry, archive the other
                self._auto_resolve_petition(p)
            changed = True
        if changed:
            self.save_petitions(petitions)
        return expired_ids

    def _auto_resolve_petition(self, petition: Petition) -> None:
        """Archive the lower-confidence entry of an expired petition."""
        if len(petition.entries) < 2:
            return
        entries = [self.get(eid) for eid in petition.entries]
        entries = [e for e in entries if e is not None]
        if len(entries) < 2:
            return
        # Sort by confidence descending — archive the loser
        entries.sort(key=lambda e: -e.confidence)
        loser = entries[-1]
        self.archive_entry(loser, ArchiveReason.CONFLICT_LOSER)

    def resolve_petition(self, petition_id: str, outcome: str) -> bool:
        """
        Resolve a petition manually.
        outcome: "a" | "b" | "both" | "neither"
          a       → keep entry[0], archive entry[1]
          b       → keep entry[1], archive entry[0]
          both    → keep both, clear conflict flags
          neither → archive both
        Returns True if the petition was found and resolved.
        """
        petitions = self.load_petitions()
        target = next((p for p in petitions if p.id == petition_id), None)
        if not target or target.status != PetitionStatus.PENDING:
            return False

        entries = [self.get(eid) for eid in target.entries]
        a = entries[0] if len(entries) > 0 else None
        b = entries[1] if len(entries) > 1 else None

        if outcome == "a":
            if b:
                self.archive_entry(b, ArchiveReason.CONFLICT_LOSER)
        elif outcome == "b":
            if a:
                self.archive_entry(a, ArchiveReason.CONFLICT_LOSER)
        elif outcome == "neither":
            for e in [a, b]:
                if e:
                    self.archive_entry(e, ArchiveReason.CONFLICT_LOSER)
        elif outcome == "both":
            # Clear conflict refs on both entries
            for e in [a, b]:
                if not e:
                    continue
                other_id = b.id if e.id == (a.id if a else None) else (a.id if a else None)
                if other_id:
                    self._remove_conflict_refs_between(e.id, other_id)

        target.status = PetitionStatus.RESOLVED
        target.resolution = outcome
        target.resolved_at = date.today()
        self.save_petitions(petitions)
        return True

    def _remove_conflict_refs_between(self, id_a: str, id_b: str) -> None:
        """Remove mutual conflict refs between exactly two entries."""
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            changed = False
            for e in entries:
                if e.id not in (id_a, id_b):
                    continue
                before = len(e.conflicts_with)
                other = id_b if e.id == id_a else id_a
                e.conflicts_with = [c for c in e.conflicts_with if c.id != other]
                if len(e.conflicts_with) != before:
                    changed = True
            if changed:
                self.save_entries(mem_type, entries)

    def compute_health(self) -> int:
        from mib.health.scorer import HealthScorer
        return HealthScorer(self).compute().health_score

    def compute_coherence(self) -> int:
        from mib.health.scorer import HealthScorer
        return HealthScorer(self).compute().coherence_score

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _superseded_labels(self, superseded_ids: list[str]) -> list[str]:
        """Return short content labels for archived entries referenced by ID."""
        if not superseded_ids:
            return []
        labels = []
        for archive_file in (self.path / ARCHIVE_DIR).glob("*.yaml"):
            raw = yaml.safe_load(archive_file.read_text(encoding="utf-8")) or []
            for item in raw:
                orig_id = item.get("original_id", "")
                if orig_id in superseded_ids:
                    content = item.get("content", orig_id)
                    labels.append(content[:60])
                    if len(labels) >= len(superseded_ids):
                        return labels
        return labels

    def _resolve_supersedes(
        self,
        ev,
        existing_map: dict,
    ) -> list[str]:
        """
        Match supersedes_hints from an event against existing entries.

        Hints are content keywords (e.g. "Java 8"). An existing entry matches
        when its content contains ALL words of any hint (case-insensitive).
        Returns the list of matching entry IDs to populate entry.supersedes.
        """
        if not ev.supersedes_hints:
            return []
        mem_type = ev.candidate_type
        candidates = list(existing_map.get(mem_type, {}).values())
        matched_ids = []
        for hint in ev.supersedes_hints:
            hint_words = hint.lower().split()
            for candidate in candidates:
                c_lower = candidate.content.lower()
                if all(w in c_lower for w in hint_words):
                    if candidate.id not in matched_ids:
                        matched_ids.append(candidate.id)
        return matched_ids

    def _remove_conflict_refs(self, archived_id: str) -> None:
        """Remove conflict refs pointing to an archived entry from all active entries."""
        for mem_type in MemoryType:
            entries = self.by_type(mem_type)
            changed = False
            for e in entries:
                before = len(e.conflicts_with)
                e.conflicts_with = [c for c in e.conflicts_with if c.id != archived_id]
                if len(e.conflicts_with) != before:
                    changed = True
            if changed:
                self.save_entries(mem_type, entries)

    @staticmethod
    def _extract_triggers(content: str) -> list[str]:
        """Extract keyword recall triggers from entry content."""
        stop_words = {
            # Italian
            "il", "lo", "la", "li", "gli", "le", "uno", "una", "un", "di", "a", "da",
            "con", "per", "tra", "fra", "su", "del", "della", "delle", "degli", "dei",
            "nel", "nella", "nelle", "negli", "nei",
            # English
            "the", "an", "of", "in", "on", "for", "with", "to", "and", "or", "but",
            "not", "that", "this", "from", "are", "has", "have", "been", "was", "is",
            # Generic domain noise (match too broadly — exclude as triggers)
            "user", "uses", "using", "used", "project", "system", "agent", "tool",
            "code", "file", "like", "also", "both", "each", "more", "some", "than",
            "when", "which", "who", "its", "over", "then", "into", "only", "their",
        }
        words = [w.strip(".,;:()\"'").lower() for w in content.split()]
        # Cap raised to 8 (was 5); cutoff remains > 3 to keep 4-char tech terms (java, ibmq, etc.)
        return [w for w in words if len(w) > 3 and w not in stop_words][:8]


# ── Conflict detection helpers (module-level, not bound to store) ─────────────

# Negation markers that flip the meaning of a statement
_NEGATION_TOKENS = frozenset({
    "not", "never", "no", "non", "mai", "senza", "without",
    "don't", "doesn't", "didn't", "cannot", "can't", "won't",
})

# Tech tokens that are mutually exclusive (e.g. "react" vs "angular")
_EXCLUSIVE_TECH_GROUPS: list[frozenset[str]] = [
    frozenset({"react", "angular", "vue", "svelte"}),
    frozenset({"postgresql", "mysql", "oracle", "mongodb", "sqlite"}),
    frozenset({"kafka", "rabbitmq", "activemq", "ibm mq", "ibmmq"}),
    frozenset({"kubernetes", "docker swarm", "nomad"}),
    frozenset({"spring boot", "quarkus", "micronaut", "dropwizard"}),
    frozenset({"java", "kotlin", "scala"}).union({"python", "javascript", "typescript", "go", "rust"}),
]


def _tokenise(content: str) -> set[str]:
    """Lowercase word-boundary tokens, bigrams included."""
    text = content.lower()
    words = [w.strip(".,;:()\"'") for w in text.split()]
    tokens = set(words)
    # Add bigrams so "ibm mq" matches as a unit
    for i in range(len(words) - 1):
        tokens.add(f"{words[i]} {words[i+1]}")
    return tokens


def _subject_overlap(tokens_a: set[str], tokens_b: set[str]) -> bool:
    """True if the two sets share at least one meaningful noun (> 3 chars, not a stop word)."""
    stop = {"user", "uses", "using", "project", "system", "always", "prefer", "prefers"}
    shared = tokens_a & tokens_b
    return any(t for t in shared if len(t) > 3 and t not in stop)


def _entries_conflict(a: MemoryEntry, b: MemoryEntry) -> bool:
    """
    Heuristic: return True when a and b likely express contradictory claims.

    Two detection strategies:
    1. Negation flip — same subject tokens but one contains a negation marker
    2. Exclusive tech — both entries name technologies from the same exclusive group
    """
    # Skip if a conflict between these two is already registered
    already_flagged = any(c.id == b.id for c in a.conflicts_with)
    if already_flagged:
        return False

    tokens_a = _tokenise(a.content)
    tokens_b = _tokenise(b.content)

    if not _subject_overlap(tokens_a, tokens_b):
        return False

    # Strategy 1: negation flip
    a_has_negation = bool(tokens_a & _NEGATION_TOKENS)
    b_has_negation = bool(tokens_b & _NEGATION_TOKENS)
    if a_has_negation != b_has_negation:
        return True

    # Strategy 2: exclusive tech groups
    for group in _EXCLUSIVE_TECH_GROUPS:
        a_tech = tokens_a & group
        b_tech = tokens_b & group
        if a_tech and b_tech and a_tech != b_tech:
            return True

    return False


def _add_conflict(entry: MemoryEntry, other: MemoryEntry) -> None:
    """Append a ConflictRef to entry.conflicts_with if not already present."""
    if any(c.id == other.id for c in entry.conflicts_with):
        return
    entry.conflicts_with.append(
        ConflictRef(
            id=other.id,
            content=other.content[:120],
            conflict_type="heuristic",
        )
    )
