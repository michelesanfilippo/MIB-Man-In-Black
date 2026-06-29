"""
Composite trigger scorer — computes whether a Neuralyzation should fire.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from mib.core.models import TriggerScore, ConflictResolution

if TYPE_CHECKING:
    from mib.memory.store import MemoryStore

DEFAULT_THRESHOLD = 0.70
HARD_FLOOR_SESSIONS = 3  # minimum sessions between Neuralyzations


class TriggerScorer:
    """
    Computes the composite trigger score from 5 signals.
    Weights are persisted in the store and updated by mib learn.
    """

    def __init__(self, store: "MemoryStore"):
        self.store = store

    def compute(self) -> TriggerScore:
        weights = self.store.load_trigger_weights()
        entries = self.store.all_active()

        if not entries:
            return TriggerScore()

        # 1. Growth velocity — delta entries per session, moving average over 5
        growth_velocity = self.store.growth_velocity()

        # 2. Low confidence ratio — % entries below confidence_min for their type
        from mib.core.models import CONFIDENCE_MIN
        below_min = sum(
            1 for e in entries if e.confidence < CONFIDENCE_MIN[e.type]
        )
        low_confidence_ratio = below_min / len(entries)

        # 3. Promotion staleness — % entries stuck at same level too long
        stale = sum(1 for e in entries if e.promotion_level_since > 6)
        promotion_staleness = stale / len(entries)

        # 4. Unresolved conflicts
        conflicted = sum(
            1 for e in entries
            if any(c.resolution == ConflictResolution.PENDING for c in e.conflicts_with)
        )
        unresolved_conflicts = min(conflicted / max(len(entries), 1), 1.0)

        # 5. Age since last Neuralyzation (normalized to 0-1 over 10 sessions)
        sessions_since = self.store.sessions_since_last_neuralyzation()
        age_since = min(sessions_since / 10.0, 1.0)

        # Composite score
        score = (
            weights.get("growth_velocity", 0.30) * growth_velocity
            + weights.get("low_confidence_ratio", 0.25) * low_confidence_ratio
            + weights.get("promotion_staleness", 0.20) * promotion_staleness
            + weights.get("unresolved_conflicts", 0.15) * unresolved_conflicts
            + weights.get("age_since_last_neuralyzation", 0.10) * age_since
        )

        # Hard floor: don't fire if below minimum session gap
        should_fire = (
            score >= DEFAULT_THRESHOLD
            and sessions_since >= HARD_FLOOR_SESSIONS
        )

        return TriggerScore(
            growth_velocity=round(growth_velocity, 3),
            low_confidence_ratio=round(low_confidence_ratio, 3),
            promotion_staleness=round(promotion_staleness, 3),
            unresolved_conflicts=round(unresolved_conflicts, 3),
            age_since_last_neuralyzation=round(age_since, 3),
            total=round(score, 3),
            should_fire=should_fire,
            weights=weights,
        )
