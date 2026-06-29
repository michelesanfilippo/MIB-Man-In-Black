"""
Health and coherence scoring.

Health (0-100):   overall DNA quality — drops on decay, conflict, staleness
Coherence (0-100): internal consistency — drops when confident entries contradict each other
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from mib.core.models import ConflictResolution, CONFIDENCE_MIN, HealthReport

if TYPE_CHECKING:
    from mib.memory.store import MemoryStore

# Conflict severity multipliers by type.
# Identity/value conflicts are far more dangerous than knowledge conflicts
# because the agent acts on them with high confidence.
_CONFLICT_SEVERITY: dict[str, float] = {
    "identity":    3.0,
    "value":       2.5,
    "constraint":  2.0,
    "pattern":     1.5,
    "fact":        1.0,
    "knowledge":   1.0,
    "preference":  0.8,
    "goal":        0.8,
}


class HealthScorer:

    def __init__(self, store: "MemoryStore"):
        self.store = store

    def compute(self) -> HealthReport:
        entries = self.store.all_active()
        trigger_score = None
        try:
            from mib.trigger.scorer import TriggerScorer
            trigger_score = TriggerScorer(self.store).compute()
        except Exception:
            from mib.core.models import TriggerScore
            trigger_score = TriggerScore()

        if not entries:
            return HealthReport(
                health_score=100,
                coherence_score=100,
                trigger_score=trigger_score,
            )

        # ── Health score ──────────────────────────────────────────────────────
        # Penalise: low confidence entries, stale promotions, conflicts
        total = len(entries)

        below_min = sum(1 for e in entries if e.confidence < CONFIDENCE_MIN[e.type])
        stale = sum(1 for e in entries if e.promotion_level_since > 6)
        conflicted = sum(
            1 for e in entries
            if any(c.resolution == ConflictResolution.PENDING for c in e.conflicts_with)
        )

        penalty = (
            (below_min / total) * 40
            + (stale / total) * 30
            + (conflicted / total) * 30
        )
        health = max(0, min(100, round(100 - penalty)))

        # ── Coherence score ───────────────────────────────────────────────────
        # High-confidence entries that conflict are dangerous. Weight by type
        # severity: an identity conflict is far worse than a knowledge conflict.
        high_conf = [e for e in entries if e.confidence >= 0.75]
        if not high_conf:
            coherence = 100
        else:
            weighted_conflict = sum(
                _CONFLICT_SEVERITY.get(e.type.value, 1.0)
                for e in high_conf
                if any(c.resolution == ConflictResolution.PENDING for c in e.conflicts_with)
            )
            # Average severity of conflicting entries across the high-conf set.
            # Using avg (not ratio) means high-severity types (identity=3.0)
            # produce a larger penalty than low-severity types (knowledge=1.0)
            # even when all entries conflict — a 100% identity conflict is worse
            # than a 100% knowledge conflict.
            conflict_severity_avg = weighted_conflict / len(high_conf)
            coherence = max(0, min(100, round(100 - conflict_severity_avg * 80)))

        pending_conflicts = sum(
            1 for e in entries
            if any(c.resolution == ConflictResolution.PENDING for c in e.conflicts_with)
        )

        promotions_available = sum(
            1 for e in entries if e.promotion_level_since > 4 and e.confidence > 0.70
        )

        return HealthReport(
            health_score=health,
            coherence_score=coherence,
            total_active=total,
            total_archived=self.store.archive_count(),
            trigger_score=trigger_score,
            pending_conflicts=pending_conflicts,
            promotions_available=promotions_available,
            pending_petitions=self.store.pending_petitions_count(),
        )
