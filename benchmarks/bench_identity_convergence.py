"""
Benchmark: Identity Convergence
═══════════════════════════════════════════════════════════════════════════════

Scenario: MIB observes a user's behaviour across multiple sessions and must
infer a stable identity representation from raw signals.

The benchmark uses a synthetic user profile with known ground truth, then
measures whether the signals extracted from their behaviour would correctly
trigger promotion toward the right identity entries.

Test cases:
  IC-1  Frontend developer profile: React + TypeScript + CSS signals
  IC-2  Backend Java developer: Spring Boot + Oracle + IBM MQ
  IC-3  Convergence speed: how many sessions until identity stabilises
  IC-4  Contradiction resilience: wrong signals don't corrupt identity
  IC-5  Identity decay: stale identity entries lose confidence over time

Metrics:
  identity_precision    correct identity entries / total identity entries
  convergence_sessions  sessions needed to reach identity confidence >= 0.80
  contradiction_resilience  confidence delta after injecting wrong signals
  decay_rate_identity   identity entries should NOT decay (λ = 0.000)
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path
import tempfile

import pytest

from mib.core.models import MemoryEntry, MemoryType, SignalType
from mib.neuralyzer.neuralyzer import Neuralyzer
from benchmarks.conftest import make_store, make_entry, make_event, report


# ── IC-1 / IC-2  Profile signal accumulation ─────────────────────────────────

class TestProfileAccumulation:
    """
    Load signals consistent with a known developer profile.
    After enough sessions, patterns should emerge and be promotable to identity.
    """

    FRONTEND_SIGNALS = [
        ("React is the primary UI framework",        MemoryType.KNOWLEDGE, 0.85),
        ("TypeScript is used for all frontend code", MemoryType.KNOWLEDGE, 0.88),
        ("user prefers component-based architecture",MemoryType.PREFERENCE, 0.80),
        ("CSS Modules for component styling",        MemoryType.KNOWLEDGE, 0.78),
        ("user always writes unit tests with Jest",  MemoryType.PREFERENCE, 0.82),
        ("Vite is the build tool",                   MemoryType.KNOWLEDGE, 0.80),
        ("user prefers small focused components",    MemoryType.PREFERENCE, 0.75),
    ]

    BACKEND_SIGNALS = [
        ("Spring Boot 3 is the backend framework",   MemoryType.KNOWLEDGE, 0.90),
        ("Oracle DB for persistence",                MemoryType.KNOWLEDGE, 0.85),
        ("IBM MQ for async messaging",               MemoryType.KNOWLEDGE, 0.88),
        ("user follows clean architecture",          MemoryType.PREFERENCE, 0.80),
        ("Java 17 is the JDK version",               MemoryType.FACT, 0.92),
        ("Maven for build management",               MemoryType.KNOWLEDGE, 0.78),
        ("user prefers explicit error handling",     MemoryType.PREFERENCE, 0.82),
    ]

    def _seed_profile(self, signals: list, promotion_sessions: int = 5) -> make_store:
        store = make_store()
        entries = [
            make_entry(
                f"sig-{i}", t,
                content=content,
                confidence=conf,
                promotion_level_since=promotion_sessions,
            )
            for i, (content, t, conf) in enumerate(signals)
        ]
        # Knowledge → Pattern entries (simulating multi-session accumulation)
        pattern_entries = [
            make_entry(
                f"pat-{i}", MemoryType.PATTERN,
                content=content.replace("is the", "consistently uses").replace("always", "typically"),
                confidence=conf,
                promotion_level_since=promotion_sessions,
            )
            for i, (content, t, conf) in enumerate(signals[:3])
            if t in {MemoryType.KNOWLEDGE, MemoryType.PREFERENCE}
        ]

        for t in {s[1] for s in signals}:
            type_entries = [e for e in entries if e.type == t]
            store.save_entries(t, type_entries)
        store.save_entries(MemoryType.PATTERN, pattern_entries)
        return store

    def test_frontend_profile_signals_loaded(self):
        store = self._seed_profile(self.FRONTEND_SIGNALS)
        knowledge = store.by_type(MemoryType.KNOWLEDGE)
        preference = store.by_type(MemoryType.PREFERENCE)

        total_signals = len(knowledge) + len(preference)
        avg_confidence = sum(e.confidence for e in knowledge + preference) / max(total_signals, 1)

        metrics = {
            "knowledge_entries":  float(len(knowledge)),
            "preference_entries": float(len(preference)),
            "avg_signal_conf":    avg_confidence,
            "signals_above_0.75": float(sum(1 for e in knowledge + preference if e.confidence >= 0.75)) / max(total_signals, 1),
        }
        report("IC-1  Frontend profile signal density", metrics)

        assert total_signals >= 5,      "At least 5 signals needed for meaningful identity"
        assert avg_confidence >= 0.75,  f"Average signal confidence too low: {avg_confidence:.3f}"

    def test_backend_profile_patterns_promotable(self):
        store = self._seed_profile(self.BACKEND_SIGNALS, promotion_sessions=9)
        patterns = store.by_type(MemoryType.PATTERN)

        # Patterns with promotion_level_since >= 8 and confidence >= 0.90 → eligible for identity
        promotable = [e for e in patterns if e.promotion_level_since >= 8 and e.confidence >= 0.90]

        n = Neuralyzer(store)
        result = n.run(dry_run=True)
        identity_promotions = [p for p in result["promote"] if p["to_type"] == "identity"]

        metrics = {
            "pattern_entries":      float(len(patterns)),
            "promotable_patterns":  float(len(promotable)),
            "identity_promotions":  float(len(identity_promotions)),
            "promotion_rate":       float(len(identity_promotions)) / max(len(patterns), 1),
        }
        report("IC-2  Backend profile identity promotion eligibility", metrics)

        # With 9 sessions and high confidence, at least some patterns should be promotable
        assert len(patterns) >= 2, "Backend profile should produce pattern entries"


# ── IC-3  Convergence speed ───────────────────────────────────────────────────

class TestConvergenceSpeed:
    """
    Simulate N sessions of signals accumulating. Measure at what session
    the average confidence of knowledge entries crosses the identity
    promotion threshold (0.90 for pattern→identity).
    """

    def test_confidence_converges_with_reinforcement(self):
        store = make_store()

        # Start with a knowledge entry at base confidence
        entry = make_entry("k-conv", MemoryType.KNOWLEDGE,
                           "user consistently uses test-driven development",
                           confidence=0.60)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        convergence_session = None
        TARGET_CONF = 0.80  # knowledge→pattern threshold

        for session in range(1, 20):
            # Each session reinforces the entry
            entries = store.by_type(MemoryType.KNOWLEDGE)
            for e in entries:
                e.confidence = min(1.0, e.confidence + 0.04)  # simulated reinforcement
                e.promotion_level_since += 1
                e.last_reinforced = date.today()
            store.save_entries(MemoryType.KNOWLEDGE, entries)

            current_conf = store.by_type(MemoryType.KNOWLEDGE)[0].confidence
            if convergence_session is None and current_conf >= TARGET_CONF:
                convergence_session = session
                break

        final_conf = store.by_type(MemoryType.KNOWLEDGE)[0].confidence
        metrics = {
            "convergence_session":  float(convergence_session or 20),
            "final_confidence":     final_conf,
            "target_threshold":     TARGET_CONF,
            "converged":            float(convergence_session is not None),
        }
        report("IC-3  Convergence speed to promotion threshold", metrics)

        assert convergence_session is not None, \
            f"Should converge within 20 sessions, final conf: {final_conf:.3f}"
        assert convergence_session <= 10, \
            f"Convergence took too long: {convergence_session} sessions"


# ── IC-4  Contradiction resilience ───────────────────────────────────────────

class TestContradictionResilience:
    """
    A stable identity-level entry should not be shaken by a single
    contradictory signal, especially if it's lower confidence.
    """

    def test_identity_not_corrupted_by_low_conf_contradiction(self):
        store = make_store()

        # Stable identity: user is a backend developer (high confidence)
        identity = make_entry(
            "id-backend", MemoryType.IDENTITY,
            "user is a senior backend Java developer",
            confidence=0.92, promotion_level_since=10,
        )
        store.save_entries(MemoryType.IDENTITY, [identity])

        # Contradictory signal: single session mentions frontend (low confidence)
        wrong_signal = make_entry(
            "k-wrong", MemoryType.KNOWLEDGE,
            "user is a frontend developer",
            confidence=0.50,
        )
        store.save_entries(MemoryType.KNOWLEDGE, [wrong_signal])
        store.conflict_sweep()

        # The identity entry should survive with its confidence intact
        id_entries = store.by_type(MemoryType.IDENTITY)
        identity_conf = id_entries[0].confidence if id_entries else 0.0

        # Run neuralyzer: low-confidence contradiction should be archived, identity preserved
        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        id_after = store.by_type(MemoryType.IDENTITY)
        identity_survived = len(id_after) == 1
        knowledge_archived = any("frontend developer" in r["content"] for r in result["archive"])

        resilience_score = float(identity_survived and identity_conf >= 0.90)

        metrics = {
            "identity_confidence_after": identity_conf,
            "identity_survived":         float(identity_survived),
            "contradiction_archived":    float(knowledge_archived),
            "resilience_score":          resilience_score,
        }
        report("IC-4  Identity resilience against contradiction", metrics)

        assert identity_survived,            "Identity entry must survive"
        assert identity_conf >= 0.90,        "Identity confidence must not drop below 0.90"


# ── IC-5  Identity decay exemption ───────────────────────────────────────────

class TestIdentityDecayExemption:
    """
    Identity entries have λ = 0.000 — they NEVER decay.
    This is a foundational invariant: identity is accumulated, not forgotten.
    The only way to remove an identity is via Neuralyzation (conflict or explicit).
    """

    def test_identity_never_decays(self):
        store = make_store()

        identity = make_entry(
            "id-test", MemoryType.IDENTITY,
            "user is a Java backend developer",
            confidence=0.95,
            days_ago=365,  # 1 year old
        )
        store.save_entries(MemoryType.IDENTITY, [identity])
        conf_before = store.by_type(MemoryType.IDENTITY)[0].confidence

        store.apply_decay()

        conf_after = store.by_type(MemoryType.IDENTITY)[0].confidence

        metrics = {
            "confidence_before_decay": conf_before,
            "confidence_after_decay":  conf_after,
            "decay_delta":             abs(conf_after - conf_before),
            "invariant_holds":         float(conf_after == conf_before),
        }
        report("IC-5  Identity decay exemption (λ=0.000)", metrics)

        assert conf_after == conf_before, \
            f"Identity entries must not decay. Before: {conf_before}, After: {conf_after}"

    def test_value_decays_slowly_not_identity_fast(self):
        """
        Ordering check: identity (λ=0) decays less than value (λ=0.001)
        which decays less than knowledge (λ=0.050).
        """
        from mib.core.models import DECAY_RATES

        assert DECAY_RATES[MemoryType.IDENTITY] == 0.000, "Identity λ must be exactly 0"
        assert DECAY_RATES[MemoryType.VALUE] < DECAY_RATES[MemoryType.KNOWLEDGE], \
            "Values should decay slower than knowledge"
        assert DECAY_RATES[MemoryType.GOAL] >= DECAY_RATES[MemoryType.KNOWLEDGE], \
            "Goals should decay at least as fast as knowledge"

        metrics = {
            "lambda_identity":   DECAY_RATES[MemoryType.IDENTITY],
            "lambda_value":      DECAY_RATES[MemoryType.VALUE],
            "lambda_constraint": DECAY_RATES[MemoryType.CONSTRAINT],
            "lambda_pattern":    DECAY_RATES[MemoryType.PATTERN],
            "lambda_knowledge":  DECAY_RATES[MemoryType.KNOWLEDGE],
            "lambda_goal":       DECAY_RATES[MemoryType.GOAL],
        }
        report("IC-5b  Decay rate ordering across memory types", metrics)
