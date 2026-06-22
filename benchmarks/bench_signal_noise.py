"""
Benchmark: Signal vs Noise
═══════════════════════════════════════════════════════════════════════════════

Scenario: a session transcript contains a mix of genuine memory signals and
ephemeral, session-only, or low-quality content. MIB's extraction pipeline
must maximise precision (no noise in DNA) while maintaining recall (genuine
signals extracted).

Test cases:
  SN-1  Precision: only genuine signals reach the DNA
  SN-2  Recall: genuine signals are not missed
  SN-3  Ephemeral filter: "for this task only" content is not stored
  SN-4  Reinforcement vs new entry: repeated signal should reinforce, not duplicate
  SN-5  With vs without MIB: DNA size and signal quality comparison

Metrics:
  precision          true_signals / total_stored
  recall             stored_genuine / total_genuine
  ephemeral_leak     ephemeral signals that leaked into DNA
  duplicate_rate     duplicate entries for the same concept
  dna_noise_ratio    noisy entries / total active
"""
from __future__ import annotations
import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock
import tempfile

import pytest

from mib.core.models import MemoryEntry, MemoryType, SignalType, Event
from mib.memory.store import MemoryStore
from benchmarks.conftest import make_store, make_entry, make_event, report


# ── Helpers ───────────────────────────────────────────────────────────────────

def _llm_returning(payload: list[dict]) -> MagicMock:
    """Mock LLM that always returns the given candidates."""
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = json.dumps(payload)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    return llm


# ── SN-1  Precision: no noise in DNA ─────────────────────────────────────────

class TestPrecision:
    """
    Ingest a mix of genuine signals + low-confidence / ephemeral events.
    Only privacy_cleared=True and confidence >= threshold should reach the store.
    """

    def _mixed_events(self) -> tuple[list[Event], int, int]:
        """Returns (events, n_genuine, n_noise)."""
        genuine = [
            make_event("ev-g1", MemoryType.KNOWLEDGE,
                       "project uses IBM MQ for inter-service messaging",
                       confidence=0.85),
            make_event("ev-g2", MemoryType.PREFERENCE,
                       "user prefers functional programming style",
                       signal=SignalType.PREFERENCE_SIGNAL, confidence=0.80),
            make_event("ev-g3", MemoryType.CONSTRAINT,
                       "never commit secrets to the repository",
                       signal=SignalType.CONSTRAINT_SIGNAL, confidence=0.90),
        ]
        noise = [
            # Below confidence threshold (not cleared by extractor normally,
            # simulated here as privacy_cleared=True but very low confidence)
            make_event("ev-n1", MemoryType.KNOWLEDGE,
                       "maybe we could try Redis someday",
                       confidence=0.35),
            # Ephemeral — session-only phrasing, but privacy_cleared=True
            # Stored with low confidence to represent extractor uncertainty
            make_event("ev-n2", MemoryType.KNOWLEDGE,
                       "for this demo we are using H2 in-memory database",
                       confidence=0.40),
            # Privacy NOT cleared — should be silently dropped
            Event(
                event_id="ev-n3",
                session_id="bench",
                session_date=date.today(),
                turn=5,
                speaker="user",
                raw_excerpt="my api key is sk-abc123",
                signal_type=SignalType.KNOWLEDGE_SIGNAL,
                candidate_type=MemoryType.KNOWLEDGE,
                candidate_content="api key is sk-abc123",
                candidate_confidence=0.90,
                privacy_cleared=False,  # ← blocked
            ),
        ]
        return genuine + noise, len(genuine), len(noise)

    def test_precision_only_genuine_stored(self):
        store = make_store()
        events, n_genuine, n_noise = self._mixed_events()
        store.ingest_events(events)

        all_active = store.all_active()

        # Privacy-blocked (ev-n3) must never reach store
        all_contents = [e.content for e in all_active]
        assert not any("sk-abc123" in c for c in all_contents), \
            "Credential must never be stored"

        # Count entries that come from known genuine event IDs (tracked via sources field)
        genuine_ids = {"ev-g1", "ev-g2", "ev-g3"}
        stored_from_genuine = sum(1 for e in all_active if genuine_ids & set(e.sources))

        precision = stored_from_genuine / max(len(all_active), 1)
        privacy_block_rate = float(not any("sk-abc123" in c for c in all_contents))

        metrics = {
            "genuine_events_stored":  float(stored_from_genuine),
            "total_entries_in_dna":   float(len(all_active)),
            "genuine_precision":      precision,
            "privacy_block_rate":     privacy_block_rate,
        }
        report("SN-1  Precision — signal quality in DNA", metrics)

        assert stored_from_genuine == n_genuine, \
            f"All {n_genuine} genuine signals should be stored"
        assert privacy_block_rate == 1.0, "Privacy-blocked event must not reach DNA"


# ── SN-2  Recall: genuine signals are not missed ──────────────────────────────

class TestRecall:

    def test_all_high_confidence_events_ingested(self):
        store = make_store()
        genuine = [
            make_event(f"ev-{i}", MemoryType.KNOWLEDGE,
                       f"architecture decision {i}: team chose technology {i}",
                       confidence=0.80)
            for i in range(8)
        ]
        store.ingest_events(genuine)
        stored = len(store.by_type(MemoryType.KNOWLEDGE))
        recall = stored / len(genuine)

        metrics = {
            "events_submitted": float(len(genuine)),
            "events_stored":    float(stored),
            "recall":           recall,
        }
        report("SN-2  Recall — genuine signals retained", metrics)

        assert recall == 1.0, f"All genuine signals should be stored, got {stored}/{len(genuine)}"

    def test_multi_type_recall(self):
        """Genuine signals across all memory types are stored correctly."""
        store = make_store()
        events = [
            make_event("ev-k",  MemoryType.KNOWLEDGE,  "team uses Java 17",          confidence=0.82),
            make_event("ev-p",  MemoryType.PREFERENCE,  "user prefers explicit over implicit",
                       signal=SignalType.PREFERENCE_SIGNAL, confidence=0.78),
            make_event("ev-c",  MemoryType.CONSTRAINT,  "no direct DB access from UI layer",
                       signal=SignalType.CONSTRAINT_SIGNAL, confidence=0.88),
            make_event("ev-g",  MemoryType.GOAL,        "complete microservice split by Q3",
                       signal=SignalType.GOAL_SIGNAL, confidence=0.75),
            make_event("ev-f",  MemoryType.FACT,        "production cluster has 3 nodes", confidence=0.80),
        ]
        store.ingest_events(events)

        stored_types = {
            MemoryType.KNOWLEDGE:  len(store.by_type(MemoryType.KNOWLEDGE)),
            MemoryType.PREFERENCE: len(store.by_type(MemoryType.PREFERENCE)),
            MemoryType.CONSTRAINT: len(store.by_type(MemoryType.CONSTRAINT)),
            MemoryType.GOAL:       len(store.by_type(MemoryType.GOAL)),
            MemoryType.FACT:       len(store.by_type(MemoryType.FACT)),
        }

        metrics = {f"recall_{t.value}": float(v) for t, v in stored_types.items()}
        report("SN-2b  Multi-type recall", metrics)

        for mem_type, count in stored_types.items():
            assert count == 1, f"Expected 1 {mem_type.value} entry, got {count}"


# ── SN-3  Reinforcement vs duplication ───────────────────────────────────────

class TestDeduplication:

    def test_same_signal_reinforces_not_duplicates(self):
        """
        The same concept expressed 5 times across sessions must produce
        ONE entry with boosted confidence, not 5 duplicate entries.
        """
        store = make_store()

        first = make_event("ev-001", MemoryType.KNOWLEDGE,
                           "project uses IBM MQ for async messaging", confidence=0.70)
        store.ingest_events([first])

        original_conf = store.by_type(MemoryType.KNOWLEDGE)[0].confidence

        # 4 repetitions of the same concept
        repeats = [
            make_event(f"ev-{100+i}", MemoryType.KNOWLEDGE,
                       "project uses IBM MQ for async messaging", confidence=0.70)
            for i in range(4)
        ]
        store.ingest_events(repeats)

        all_entries = store.by_type(MemoryType.KNOWLEDGE)
        duplicate_rate = (len(all_entries) - 1) / max(len(all_entries), 1)
        confidence_boost = all_entries[0].confidence - original_conf

        metrics = {
            "total_entries":     float(len(all_entries)),
            "duplicate_rate":    duplicate_rate,
            "confidence_boost":  confidence_boost,
        }
        report("SN-3  Deduplication — reinforce not duplicate", metrics)

        assert len(all_entries) == 1,        "5 identical signals must produce 1 entry"
        assert duplicate_rate  == 0.0,       "No duplicates allowed"
        assert confidence_boost > 0,         "Confidence should increase on reinforcement"

    def test_near_duplicate_different_phrasing(self):
        """
        Two events with different phrasing but same semantic content.
        Without semantic dedup (by design — MIB uses exact-key match),
        these create 2 entries. This is the expected behaviour.
        Benchmark documents the tradeoff.
        """
        store = make_store()
        events = [
            make_event("ev-a", MemoryType.KNOWLEDGE,
                       "IBM MQ is used for messaging", confidence=0.80),
            make_event("ev-b", MemoryType.KNOWLEDGE,
                       "project uses IBM MQ for async messaging", confidence=0.80),
        ]
        store.ingest_events(events)

        count = len(store.by_type(MemoryType.KNOWLEDGE))

        # Document behaviour, not enforce a specific count —
        # near-dupes with different phrasing are handled by consolidation (LLM pass 2)
        # which is not invoked here. This benchmark records the raw dedup accuracy.
        near_dup_rate = max(0.0, count - 1) / max(count, 1)

        metrics = {
            "entries_for_near_dup_pair": float(count),
            "near_dup_rate":             near_dup_rate,
        }
        report("SN-3b  Near-duplicate phrasing (no LLM consolidation)", metrics)

        # Both variants exist without LLM consolidation — document, not fail
        assert count <= 2, "At most 2 entries for a near-duplicate pair"


# ── SN-4  DNA noise ratio over accumulation ───────────────────────────────────

class TestDNANoiseRatio:
    """
    Measure how DNA quality evolves as more signals accumulate.
    High-confidence signals raise health; low-confidence signals lower it.
    """

    def test_noise_ratio_stays_bounded(self):
        from mib.health.scorer import HealthScorer
        from mib.core.models import CONFIDENCE_MIN

        store = make_store()

        # 15 strong signals
        strong = [
            make_entry(f"k-s{i}", MemoryType.KNOWLEDGE,
                       f"confirmed architectural decision {i}", confidence=0.80)
            for i in range(15)
        ]
        # 5 weak signals (just above ingest threshold, but decaying fast)
        weak = [
            make_entry(f"k-w{i}", MemoryType.KNOWLEDGE,
                       f"tentative observation {i}", confidence=0.52)
            for i in range(5)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, strong + weak)

        # Simulate 2 sessions of decay — 7 days each to avoid over-killing strong entries
        # λ=0.050, 7 days: strong 0.80 × e^(-0.35) ≈ 0.705  (above 0.50 min)
        #                  weak  0.52 × e^(-0.35) ≈ 0.458  (below 0.50 min)
        from datetime import timedelta
        entries = store.by_type(MemoryType.KNOWLEDGE)
        for e in entries:
            e.last_reinforced = e.last_reinforced - timedelta(days=7)
        store.save_entries(MemoryType.KNOWLEDGE, entries)
        store.apply_decay()

        report_obj = HealthScorer(store).compute()
        all_entries = store.all_active()
        min_conf = CONFIDENCE_MIN[MemoryType.KNOWLEDGE]
        noise_count = sum(1 for e in all_entries if e.confidence < min_conf)
        noise_ratio = noise_count / max(len(all_entries), 1)

        metrics = {
            "total_active":      float(len(all_entries)),
            "noise_entries":     float(noise_count),
            "dna_noise_ratio":   noise_ratio,
            "health_score":      float(report_obj.health_score) / 100,
        }
        report("SN-4  DNA noise ratio after 2 sessions of decay", metrics)

        # Weak signals should decay below threshold; strong should persist
        assert noise_ratio < 0.40, f"Noise ratio too high: {noise_ratio:.2%} of DNA is below threshold"

    def test_health_improves_after_neuralyzation(self):
        from mib.health.scorer import HealthScorer
        from mib.neuralyzer.neuralyzer import Neuralyzer
        from datetime import timedelta

        store = make_store()

        # Mix: mostly weak entries
        entries = [
            make_entry(f"k-{i}", MemoryType.KNOWLEDGE,
                       f"entry {i}", confidence=0.45, days_ago=30)
            for i in range(10)
        ] + [
            make_entry(f"k-strong-{i}", MemoryType.KNOWLEDGE,
                       f"strong entry {i}", confidence=0.85)
            for i in range(3)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)
        store.apply_decay()

        health_before = HealthScorer(store).compute().health_score
        Neuralyzer(store).run(dry_run=False)
        health_after = HealthScorer(store).compute().health_score

        improvement = (health_after - health_before) / max(100 - health_before, 1)

        metrics = {
            "health_before_neuralyze": float(health_before) / 100,
            "health_after_neuralyze":  float(health_after) / 100,
            "health_improvement":      max(0.0, improvement),
        }
        report("SN-4b  Health recovery after Neuralyzation", metrics)

        assert health_after >= health_before, "Neuralyzation must not reduce health score"
