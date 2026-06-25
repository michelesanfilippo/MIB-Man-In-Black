"""
mib learn — post-session calibration.

Mines correction/confusion/stale patterns from the session transcript
and shadow hold outcomes to adjust trigger weights, decay rates,
and archival/promotion thresholds.
"""
from __future__ import annotations
import re
from datetime import date
from typing import TYPE_CHECKING

from mib.core.models import MemoryType

if TYPE_CHECKING:
    from mib.memory.store import MemoryStore
    from mib.trigger.scorer import TriggerScorer

# Regex patterns for session signals
CORRECTION_PATTERNS = [
    r"no[,\s]+ti avevo detto",
    r"ricordati che",
    r"te l['\s]avevo già detto",
    r"no[,\s]+remember",
    r"i already told you",
    r"you forgot",
    r"as i mentioned",
]

CONFUSION_PATTERNS = [
    r"questo è sbagliato",
    r"stai usando informazioni sbagliate",
    r"that('s| is) (wrong|incorrect|outdated)",
    r"you're contradicting",
]

STALE_PATTERNS = [
    r"quello è obsoleto",
    r"abbiamo già aggiornato",
    r"we already (updated|migrated|changed)",
    r"that('s| is) old",
    r"we don't (use|do) that anymore",
]

RECALL_MISS_PATTERNS = [
    r"come ti ho detto prima",
    r"as I said (before|earlier|previously)",
    r"we (discussed|talked about) this",
    r"you should (know|remember) that",
]

WEIGHT_DELTA = 0.04   # base adjustment step per signal found
WEIGHT_DELTA_ACCEL = 0.08  # accelerated step when same pattern fires 3+ sessions in a row
MAX_WEIGHT = 0.50
MIN_WEIGHT = 0.05


class MibLearn:
    """
    Analyses session signals and shadow hold outcomes to adaptively
    calibrate trigger weights, decay rates, and thresholds.
    """

    def __init__(self, store: "MemoryStore", trigger: "TriggerScorer"):
        self.store = store
        self.trigger = trigger

    RECALIBRATE_EVERY = 30  # sessions between growth_velocity recalibrations

    def run(self, session_transcript: str = "") -> dict:
        adjustments = []

        if session_transcript:
            adjustments.extend(self._analyse_transcript(session_transcript))

        adjustments.extend(self._analyse_shadow_holds())
        adjustments.extend(self._analyse_obsolescence())

        if adjustments:
            consecutive = self._consecutive_signal_count(adjustments)
            self._apply_adjustments(adjustments, consecutive)
            self.store.append_learn_log(adjustments)

        # Periodic recalibration of growth_velocity normaliser
        self._maybe_recalibrate_growth()

        return {"adjustments": adjustments}

    def _maybe_recalibrate_growth(self) -> None:
        total = self.store._total_sessions_logged()
        if total > 0 and total % self.RECALIBRATE_EVERY == 0:
            try:
                self.store.recalibrate_growth()
            except Exception:
                pass

    # ── Transcript mining ─────────────────────────────────────────────────────

    def _analyse_transcript(self, transcript: str) -> list[dict]:
        adjustments = []
        text = transcript.lower()

        if self._matches_any(text, CORRECTION_PATTERNS):
            adjustments.append({
                "signal": "archival_threshold_global",
                "direction": "up",
                "reason": "correction pattern detected — archived too early",
            })

        if self._matches_any(text, CONFUSION_PATTERNS):
            adjustments.append({
                "signal": "w4_unresolved_conflicts",
                "direction": "up",
                "reason": "confusion pattern — unresolved conflict was impactful",
            })

        if self._matches_any(text, STALE_PATTERNS):
            adjustments.append({
                "signal": "lambda_all",
                "direction": "up",
                "reason": "stale reference — decay rate too slow",
            })

        if self._matches_any(text, RECALL_MISS_PATTERNS):
            adjustments.append({
                "signal": "recall_threshold",
                "direction": "down",
                "reason": "recall miss — inject more aggressively",
            })

        return adjustments

    # ── Shadow hold analysis ──────────────────────────────────────────────────

    def _analyse_shadow_holds(self) -> list[dict]:
        """
        Check shadow_hold entries whose observation window has elapsed.
        If referenced → archival was wrong (raise threshold).
        If not referenced → archival was correct (lower threshold slightly).
        """
        adjustments = []
        resolved = self.store.resolve_shadow_holds()

        for outcome in resolved:
            if outcome["was_referenced"]:
                adjustments.append({
                    "signal": f"archival_threshold_{outcome['type']}",
                    "direction": "up",
                    "reason": f"shadow hold for {outcome['id']} was referenced — wrong to archive",
                })
            else:
                adjustments.append({
                    "signal": f"archival_threshold_{outcome['type']}",
                    "direction": "down_small",
                    "reason": f"shadow hold for {outcome['id']} not referenced — correct",
                })

        return adjustments

    # ── Obsolescence analysis ─────────────────────────────────────────────────

    def _analyse_obsolescence(self) -> list[dict]:
        """
        If a type has had > 60% of its entries archived within 3 sessions
        of creation in the last 5 Neuralyzations, its decay rate or
        max_entries is too generous.
        """
        adjustments = []
        stats = self.store.recent_archival_stats()

        for type_name, stat in stats.items():
            if stat.get("early_archive_ratio", 0) > 0.6:
                adjustments.append({
                    "signal": f"lambda_{type_name}",
                    "direction": "up",
                    "reason": f"obsolescence pattern: {stat['early_archive_ratio']:.0%} of {type_name} archived early",
                })

        return adjustments

    # ── Consecutive pattern tracking ─────────────────────────────────────────

    def _consecutive_signal_count(self, current_adjustments: list[dict]) -> dict[str, int]:
        """
        Returns {signal: consecutive_count} for signals present in current
        adjustments. Looks back through the learn log to count how many
        consecutive sessions the same signal has fired.
        """
        path = self.store.path / "telemetry" / "learn_log.yaml"
        if not path.exists():
            return {}

        log = __import__("yaml").safe_load(path.read_text()) or []
        current_signals = {a["signal"] for a in current_adjustments}
        counts: dict[str, int] = {s: 1 for s in current_signals}

        for past_entry in reversed(log):
            past_signals = {a["signal"] for a in past_entry.get("adjustments", [])}
            for sig in list(counts):
                if sig in past_signals:
                    counts[sig] += 1
                else:
                    del counts[sig]
            if not counts:
                break

        return counts

    # ── Application ───────────────────────────────────────────────────────────

    def _apply_adjustments(self, adjustments: list[dict], consecutive: dict[str, int] | None = None) -> None:
        weights = self.store.load_trigger_weights()
        decay_rates = self.store.load_decay_rates()
        thresholds = self.store.load_archival_thresholds()

        consecutive = consecutive or {}

        for adj in adjustments:
            signal = adj["signal"]
            direction = adj["direction"]
            # Accelerate if the same signal has fired 3+ consecutive sessions
            base = WEIGHT_DELTA_ACCEL if consecutive.get(signal, 1) >= 3 else WEIGHT_DELTA
            delta = base if direction == "up" else (-base if direction == "down" else -base * 0.3)

            if signal.startswith("w") and "_" in signal:
                key = signal.replace("w4_", "").replace("w3_", "").replace("w2_", "").replace("w1_", "")
                # Map signal names to weight keys
                weight_map = {
                    "unresolved_conflicts": "unresolved_conflicts",
                    "growth_velocity": "growth_velocity",
                    "low_confidence_ratio": "low_confidence_ratio",
                    "promotion_staleness": "promotion_staleness",
                    "age_since_last_neuralyzation": "age_since_last_neuralyzation",
                }
                if key in weight_map:
                    weights[weight_map[key]] = max(MIN_WEIGHT, min(MAX_WEIGHT, weights.get(weight_map[key], 0.15) + delta))

            elif signal.startswith("lambda_"):
                type_key = signal.replace("lambda_", "")
                if type_key == "all":
                    for t in MemoryType:
                        if t != MemoryType.IDENTITY and t != MemoryType.VALUE:
                            decay_rates[t.value] = round(decay_rates.get(t.value, 0.05) + delta * 0.5, 4)
                else:
                    decay_rates[type_key] = round(decay_rates.get(type_key, 0.05) + delta * 0.5, 4)

            elif signal.startswith("archival_threshold_"):
                type_key = signal.replace("archival_threshold_", "")
                thresholds[type_key] = round(thresholds.get(type_key, 0.50) + delta, 3)

        self.store.save_trigger_weights(weights)
        self.store.save_decay_rates(decay_rates)
        self.store.save_archival_thresholds(thresholds)

    @staticmethod
    def _matches_any(text: str, patterns: list[str]) -> bool:
        return any(re.search(p, text, re.IGNORECASE) for p in patterns)
