"""
The Neuralyzer — MIB's core curation operation.

Decides what to archive, promote, consolidate, and protect.
Can run as dry_run (preview) or live.
"""
from __future__ import annotations
import math
from datetime import date
from typing import TYPE_CHECKING

from mib.core.models import (
    ArchiveReason, MemoryEntry, MemoryType,
    DECAY_RATES, CONFIDENCE_MIN, ARCHIVE_TTL,
)

if TYPE_CHECKING:
    from mib.memory.store import MemoryStore


# Promotion rules: (from_type, to_type) -> required conditions
PROMOTION_RULES: dict[tuple[MemoryType, MemoryType], dict] = {
    (MemoryType.KNOWLEDGE, MemoryType.PATTERN): {
        "min_sessions": 4,
        "min_confidence": 0.80,
        "max_conflicts": 0,
    },
    (MemoryType.PREFERENCE, MemoryType.PATTERN): {
        "min_sessions": 3,
        "min_confidence": 0.75,
        "max_conflicts": 0,
    },
    (MemoryType.PATTERN, MemoryType.IDENTITY): {
        "min_sessions": 8,
        "min_confidence": 0.90,
        "max_conflicts": 0,
    },
    (MemoryType.VALUE, MemoryType.IDENTITY): {
        "min_sessions": 10,
        "min_confidence": 0.92,
        "max_conflicts": 0,
    },
    (MemoryType.FACT, MemoryType.CONSTRAINT): {
        "min_sessions": 2,
        "min_confidence": 0.85,
        "max_conflicts": 0,
    },
}

# Auto-protect thresholds
PROTECT_MIN_CONFIDENCE = 0.95
PROTECT_MIN_SESSIONS = 5
PROTECT_ELIGIBLE_TYPES = {MemoryType.IDENTITY, MemoryType.VALUE, MemoryType.CONSTRAINT}


class Neuralyzer:
    """
    Executes or previews a Neuralyzation pass on the memory store.
    """

    def __init__(self, store: "MemoryStore", llm=None):
        self.store = store
        self.llm = llm

    def run(self, dry_run: bool = False) -> dict:
        """
        Run Neuralyzation.
        Returns a dict with actions taken (or to be taken if dry_run).
        """
        health_before = self.store.compute_health()
        coherence_before = self.store.compute_coherence()

        plan = self._build_plan()

        if not dry_run:
            self._apply_plan(plan)

        health_after = self.store.compute_health() if not dry_run else health_before
        coherence_after = self.store.compute_coherence() if not dry_run else coherence_before

        return {
            "archive": [self._entry_dict(e, r) for e, r in plan["archive"]],
            "promote": [self._promotion_dict(e, t) for e, t in plan["promote"]],
            "consolidate": plan["consolidate"],
            "protect": [self._entry_dict(e, "auto") for e in plan["protect"]],
            "petition": [
                {"entry_a": a.id, "entry_b": b.id,
                 "content_a": a.content[:60], "content_b": b.content[:60]}
                for a, b in plan["petition"]
            ],
            "health_before": health_before,
            "health_after": health_after,
            "coherence_before": coherence_before,
            "coherence_after": coherence_after,
            "health_delta": health_after - health_before,
            "dry_run": dry_run,
        }

    # ── Plan building ─────────────────────────────────────────────────────────

    def _build_plan(self) -> dict:
        all_entries = self.store.all_active()
        today = date.today()

        to_archive: list[tuple[MemoryEntry, ArchiveReason]] = []
        to_promote: list[tuple[MemoryEntry, MemoryType]] = []
        to_consolidate: list[dict] = []
        to_protect: list[MemoryEntry] = []
        to_petition: list[tuple[MemoryEntry, MemoryEntry]] = []

        for entry in all_entries:
            if entry.protected:
                continue

            # Archive: confidence below minimum
            min_conf = CONFIDENCE_MIN[entry.type]
            if entry.confidence < min_conf:
                to_archive.append((entry, ArchiveReason.LOW_CONFIDENCE))
                continue

            # Archive: goal with expired TTL
            if entry.type == MemoryType.GOAL:
                days_old = (today - entry.created_at).days
                if days_old > 90:  # goals older than 90 days without reinforcement
                    to_archive.append((entry, ArchiveReason.GOAL_EXPIRED))
                    continue

            # Archive: conflict loser (gap > 0.10 → auto-resolve; gap ≤ 0.10 → petition).
            for conflict in entry.conflicts_with:
                if conflict.resolution == "pending":
                    other = self.store.get(conflict.id)
                    if other:
                        conf_gap = other.confidence - entry.confidence
                        small_gap = abs(conf_gap) <= 0.10
                        if small_gap:
                            # Ambiguous: escalate to MIB Council instead of
                            # auto-archiving — user decides which entry wins.
                            to_petition.append((entry, other))
                        elif conf_gap > 0.10:
                            to_archive.append((entry, ArchiveReason.CONFLICT_LOSER))
                            break

            # Promote: check promotion rules
            target_type = self._eligible_for_promotion(entry)
            if target_type:
                to_promote.append((entry, target_type))

            # Auto-protect: high confidence, stable type, many sessions
            if self._eligible_for_auto_protect(entry):
                to_protect.append(entry)

        # Control arm: shadow hold ~10% of archive decisions
        final_archive = self._apply_shadow_hold(to_archive)

        return {
            "archive": final_archive,
            "promote": to_promote,
            "consolidate": to_consolidate,
            "protect": to_protect,
            "petition": to_petition,
        }

    def _eligible_for_promotion(self, entry: MemoryEntry) -> MemoryType | None:
        pending_conflicts = sum(
            1 for c in entry.conflicts_with if c.resolution == "pending"
        )
        for (from_type, to_type), rules in PROMOTION_RULES.items():
            if entry.type != from_type:
                continue
            if (
                entry.promotion_level_since >= rules["min_sessions"]
                and entry.confidence >= rules["min_confidence"]
                and pending_conflicts <= rules["max_conflicts"]
            ):
                return to_type
        return None

    def _eligible_for_auto_protect(self, entry: MemoryEntry) -> bool:
        if entry.protected:
            return False
        if entry.type not in PROTECT_ELIGIBLE_TYPES:
            return False
        if entry.confidence < PROTECT_MIN_CONFIDENCE:
            return False
        if entry.promotion_level_since < PROTECT_MIN_SESSIONS:
            return False
        has_conflicts = any(c.resolution == "pending" for c in entry.conflicts_with)
        return not has_conflicts

    _SHADOW_HOLD_RATE = 0.10  # target ~10% of archive decisions

    def _apply_shadow_hold(
        self, archive_list: list[tuple[MemoryEntry, ArchiveReason]]
    ) -> list[tuple[MemoryEntry, ArchiveReason]]:
        """
        Mark ~10% of archive decisions as shadow_hold for the control arm.

        Uses a seeded RNG (seed = total sessions logged) so each Neuralyzation
        run is reproducible.  The seed is persisted to telemetry so it can be
        audited or replayed.
        """
        import random

        seed = self.store._total_sessions_logged()
        rng = random.Random(seed)
        self.store.append_shadow_seed(seed)

        result = []
        for entry, reason in archive_list:
            if rng.random() < self._SHADOW_HOLD_RATE:
                entry.shadow_hold = True
            result.append((entry, reason))
        return result

    # ── Plan application ──────────────────────────────────────────────────────

    def _apply_plan(self, plan: dict) -> None:
        today = date.today()

        for entry, reason in plan["archive"]:
            if not entry.shadow_hold:
                self.store.archive_entry(entry, reason=reason)
            else:
                self.store.mark_shadow_hold(entry.id)

        for entry, target_type in plan["promote"]:
            self.store.promote_entry(entry, to_type=target_type)

        for entry in plan["protect"]:
            self.store.protect_entry(
                entry.id,
                protected_by="mib_auto",
                reason=f"conf ≥ {PROTECT_MIN_CONFIDENCE} for {entry.promotion_level_since} sessions, 0 conflicts",
                since=today,
            )

        for entry_a, entry_b in plan["petition"]:
            self.store.add_petition(entry_a, entry_b)

        # Serialise plan to JSON-safe dicts before persisting — Pydantic objects
        # are not natively YAML-serializable.
        serialisable = {
            "archive": [self._entry_dict(e, r) for e, r in plan["archive"]],
            "promote": [self._promotion_dict(e, t) for e, t in plan["promote"]],
            "consolidate": plan["consolidate"],
            "protect": [self._entry_dict(e, "auto") for e in plan["protect"]],
            "petition": [
                {"entry_a": a.id, "entry_b": b.id}
                for a, b in plan["petition"]
            ],
        }
        self.store.save_session_diff(serialisable)

        # Write a neuralyzation marker so the age counter resets correctly
        self.store.append_neuralyzation_marker()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _entry_dict(self, entry: MemoryEntry, reason) -> dict:
        return {
            "id": entry.id,
            "type": entry.type.value,
            "content": entry.content,
            "confidence": round(entry.confidence, 2),
            "reason": str(reason.value) if hasattr(reason, "value") else str(reason),
            "shadow_hold": entry.shadow_hold,
        }

    def _promotion_dict(self, entry: MemoryEntry, target: MemoryType) -> dict:
        return {
            "id": entry.id,
            "from_type": entry.type.value,
            "to_type": target.value,
            "content": entry.content,
            "confidence": round(entry.confidence, 2),
            "sessions_at_level": entry.promotion_level_since,
        }
