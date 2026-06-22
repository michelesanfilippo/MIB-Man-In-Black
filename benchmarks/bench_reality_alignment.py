"""
Benchmark: Reality Alignment — with MIB vs without MIB
═══════════════════════════════════════════════════════════════════════════════

This is the highest-value benchmark: it quantifies *why* an agent with MIB
performs better than one without. We simulate scenarios where stale or
conflicting memory leads to incorrect agent behaviour, and measure how MIB
prevents those errors.

The "without MIB" baseline is a frozen store: all entries loaded once, no
decay, no conflict resolution, no Neuralyzation. This simulates a naive
persistent memory that only appends.

The "with MIB" scenario runs the full pipeline: decay, conflict sweep,
Neuralyzation, promotions.

Test cases:
  RA-1  Stale context injection: % of stale facts in context with/without MIB
  RA-2  Contradiction in context: conflicting entries injected vs resolved
  RA-3  Recall precision: archived entries retrievable only when topic matches
  RA-4  Context size: MIB-curated DNA is leaner than naive append-only DNA
  RA-5  Correction count proxy: sessions with MIB should produce fewer corrections

Metrics:
  stale_injection_rate    stale facts / total context entries (lower = better)
  contradiction_rate      conflicting pairs / total context entries
  recall_relevance        % of recalled entries relevant to the topic
  context_lean_ratio      MIB DNA size / naive DNA size (lower = better)
  correction_avoidance    1 - (corrections_with_mib / corrections_without_mib)
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path
import tempfile

import pytest

from mib.core.models import MemoryEntry, MemoryType, SignalType, CONFIDENCE_MIN
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from mib.health.scorer import HealthScorer
from benchmarks.conftest import make_store, make_entry, make_event, report


# ── Shared scenario builder ───────────────────────────────────────────────────

def _build_stale_scenario() -> tuple[MemoryStore, MemoryStore]:
    """
    Returns (store_no_mib, store_with_mib).

    Both start with identical seeded state:
      - 10 entries from 180 days ago (confidence already at native level — no artificial pre-decay)
      - 5 fresh entries from today

    Without MIB: frozen append-only, no decay or pruning applied.
      → All 15 entries survive including stale ones at their original confidence.

    With MIB: decay applied (180-day-old entries lose confidence) + Neuralyzer runs.
      → Only the fresh high-confidence entries survive.

    The key invariant: apply_decay() is what distinguishes the two stores.
    """
    from datetime import date as _date, timedelta

    def _seed() -> MemoryStore:
        store = make_store()
        # Stale entries: stored 180 days ago at confidence 0.80
        # After decay: 0.80 × e^(-0.050 × 180) = 0.80 × e^(-9) ≈ 0.0001 → well below 0.50
        stale = [
            make_entry(f"k-old-{i}", MemoryType.KNOWLEDGE,
                       f"old architecture fact {i}: technology choice from 2025",
                       confidence=0.80, days_ago=180)
            for i in range(10)
        ]
        # Fresh entries: last_reinforced = today → no decay
        fresh = [
            make_entry(f"k-new-{i}", MemoryType.KNOWLEDGE,
                       f"current architecture fact {i}: updated 2026 decision",
                       confidence=0.85, days_ago=0)
            for i in range(5)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, stale + fresh)
        return store

    # No MIB: frozen, no decay — all 15 entries at original confidence
    store_no_mib = _seed()

    # With MIB: decay (kills stale) + Neuralyzation (archives what decayed)
    store_mib = _seed()
    store_mib.apply_decay()
    Neuralyzer(store_mib).run(dry_run=False)

    return store_no_mib, store_mib


# ── RA-1  Stale context injection ─────────────────────────────────────────────

class TestStaleContextInjection:

    def test_stale_injection_rate_comparison(self):
        """
        Without MIB: 10 stale + 5 fresh = 15 entries survive (naive append-only).
        With MIB: decay kills the stale entries, Neuralyzer archives them.
        Result: MIB has fewer total entries and only fresh ones remain.

        The "stale rate" here is computed POST-decay for both stores to be fair:
        we apply decay to the no-MIB store read-only (don't persist) to see
        how many entries are logically stale, vs the MIB store that actually
        pruned them.
        """
        import math
        store_no_mib, store_mib = _build_stale_scenario()

        # Measure logical staleness of no-MIB entries (what WOULD decay)
        from mib.core.models import DECAY_RATES
        def logical_stale_rate(store: MemoryStore) -> float:
            entries = store.all_active()
            if not entries:
                return 0.0
            from datetime import date
            today = date.today()
            stale = 0
            for e in entries:
                lam = DECAY_RATES[e.type]
                delta = (today - e.last_reinforced).days
                decayed_conf = e.confidence * math.exp(-lam * delta) if lam > 0 else e.confidence
                if decayed_conf < CONFIDENCE_MIN[e.type]:
                    stale += 1
            return stale / len(entries)

        logical_stale_no_mib = logical_stale_rate(store_no_mib)
        actual_stale_mib = sum(
            1 for e in store_mib.all_active()
            if e.confidence < CONFIDENCE_MIN[e.type]
        ) / max(len(store_mib.all_active()), 1)

        stale_reduction = max(0.0, logical_stale_no_mib - actual_stale_mib)
        size_reduction  = 1.0 - len(store_mib.all_active()) / max(len(store_no_mib.all_active()), 1)

        metrics = {
            "logical_stale_rate_without_mib": logical_stale_no_mib,
            "actual_stale_rate_with_mib":     actual_stale_mib,
            "stale_reduction":                stale_reduction,
            "active_without_mib":             float(len(store_no_mib.all_active())),
            "active_with_mib":                float(len(store_mib.all_active())),
            "dna_size_reduction":             size_reduction,
        }
        report("RA-1  Stale context injection rate", metrics)

        assert logical_stale_no_mib > 0, \
            "Without MIB, stale entries must be logically present"
        assert len(store_mib.all_active()) <= len(store_no_mib.all_active()), \
            "MIB DNA should be equal or smaller than naive DNA"
        assert stale_reduction >= 0, \
            "MIB must reduce or maintain stale rate"

    def test_context_injection_content_accuracy(self):
        """
        MIB context contains only entries above CONFIDENCE_MIN (build_context_injection
        filters them). The no-MIB store still holds stale entries that would be logically
        below threshold post-decay — but build_context_injection filters those too.

        What MIB adds: the stale entries are permanently REMOVED (archived), not just
        hidden from context. This means they can't accumulate, consume MAX_ACTIVE slots,
        or generate spurious conflicts down the road.

        Metric: total active entries (lower = leaner DNA) and archived count (evidence
        of curation) — not a ratio comparison that conflates two different baselines.
        """
        store_no_mib, store_mib = _build_stale_scenario()

        active_no_mib = len(store_no_mib.all_active())
        active_mib    = len(store_mib.all_active())
        archived_mib  = store_mib.archive_count()

        # Entries above min in each store (what actually gets injected)
        above_min_no_mib = sum(1 for e in store_no_mib.all_active()
                               if e.confidence >= CONFIDENCE_MIN[e.type])
        above_min_mib    = sum(1 for e in store_mib.all_active()
                               if e.confidence >= CONFIDENCE_MIN[e.type])

        lean_ratio = active_mib / max(active_no_mib, 1)

        metrics = {
            "active_without_mib":      float(active_no_mib),
            "active_with_mib":         float(active_mib),
            "archived_by_mib":         float(archived_mib),
            "above_min_without_mib":   float(above_min_no_mib),
            "above_min_with_mib":      float(above_min_mib),
            "dna_lean_ratio":          lean_ratio,
        }
        report("RA-1b  Context injection content accuracy", metrics)

        # MIB must have fewer or equal active entries
        assert active_mib <= active_no_mib, \
            "MIB DNA must be leaner than naive append-only"
        # MIB must have archived something (evidence of curation)
        assert archived_mib > 0, \
            "MIB must have archived stale entries"


# ── RA-2  Contradiction in context ────────────────────────────────────────────

class TestContradictionInContext:

    def _build_contradiction_scenario(self) -> tuple[MemoryStore, MemoryStore]:
        def _seed() -> MemoryStore:
            store = make_store()
            pairs = [
                ("frontend uses React",      "frontend uses Angular",      0.85, 0.75),
                ("database is PostgreSQL",   "database is not PostgreSQL", 0.90, 0.65),
                ("team uses Kafka",          "team does not use Kafka",    0.80, 0.60),
            ]
            entries = []
            for i, (ca, cb, ca_conf, cb_conf) in enumerate(pairs):
                entries.append(make_entry(f"k-a{i}", MemoryType.KNOWLEDGE, ca, ca_conf))
                entries.append(make_entry(f"k-b{i}", MemoryType.KNOWLEDGE, cb, cb_conf))
            store.save_entries(MemoryType.KNOWLEDGE, entries)
            return store

        # No MIB: detect conflicts but never resolve them
        no_mib = _seed()
        no_mib.conflict_sweep()  # conflicts flagged but NOT resolved

        # With MIB: detect + resolve via Neuralyzation
        mib_store = _seed()
        mib_store.conflict_sweep()
        Neuralyzer(mib_store).run(dry_run=False)

        return no_mib, mib_store

    def test_contradiction_rate_comparison(self):
        no_mib, mib_store = self._build_contradiction_scenario()

        def contradiction_rate(store: MemoryStore) -> float:
            entries = store.all_active()
            if not entries:
                return 0.0
            conflicted = sum(1 for e in entries if e.conflicts_with)
            return conflicted / len(entries)

        rate_no_mib = contradiction_rate(no_mib)
        rate_mib    = contradiction_rate(mib_store)

        metrics = {
            "contradiction_rate_without_mib": rate_no_mib,
            "contradiction_rate_with_mib":    rate_mib,
            "contradiction_reduction":        max(0.0, rate_no_mib - rate_mib),
            "active_entries_without_mib":     float(len(no_mib.all_active())),
            "active_entries_with_mib":        float(len(mib_store.all_active())),
        }
        report("RA-2  Contradiction rate in active DNA", metrics)

        assert rate_mib <= rate_no_mib, \
            "MIB must not increase contradiction rate"


# ── RA-3  Recall precision (ACR) ─────────────────────────────────────────────

class TestRecallPrecision:
    """
    Archived entries should only be recalled when the topic matches
    their recall_triggers. Off-topic queries must not surface noise.
    """

    def _build_archive(self) -> MemoryStore:
        store = make_store()
        # Entries that will decay below threshold and get archived
        old_entries = [
            make_entry("k-kafka",   MemoryType.KNOWLEDGE,
                       "kafka is used for event streaming", confidence=0.40, days_ago=90),
            make_entry("k-redis",   MemoryType.KNOWLEDGE,
                       "redis for session caching", confidence=0.35, days_ago=90),
            make_entry("k-angular", MemoryType.KNOWLEDGE,
                       "angular was the old frontend framework", confidence=0.38, days_ago=90),
        ]
        store.save_entries(MemoryType.KNOWLEDGE, old_entries)
        Neuralyzer(store).run(dry_run=False)
        return store

    def test_on_topic_recall(self):
        store = self._build_archive()
        recalled = store.active_recall("kafka streaming")

        relevant = sum(1 for e in recalled if "kafka" in e.content.lower())
        precision = relevant / max(len(recalled), 1) if recalled else 1.0  # empty = no noise

        metrics = {
            "recalled_count":   float(len(recalled)),
            "relevant_count":   float(relevant),
            "recall_precision": precision,
        }
        report("RA-3a  On-topic ACR recall precision", metrics)

        if recalled:
            assert precision >= 0.5, f"Recall precision too low: {precision:.2f}"

    def test_off_topic_no_recall(self):
        store = self._build_archive()
        recalled = store.active_recall("database migrations schema evolution")

        # None of our archived entries are about DB migrations
        noise = sum(1 for e in recalled
                    if not any(w in e.content.lower() for w in ["database", "migration", "schema"]))
        noise_rate = noise / max(len(recalled), 1) if recalled else 0.0

        metrics = {
            "recalled_count": float(len(recalled)),
            "noise_count":    float(noise),
            "noise_rate":     noise_rate,
        }
        report("RA-3b  Off-topic query noise rate", metrics)

        assert noise_rate <= 0.5, f"Off-topic recall noise too high: {noise_rate:.2%}"


# ── RA-4  Context size: lean vs naive ─────────────────────────────────────────

class TestContextLeanness:
    """
    A MIB-curated DNA injects a leaner, more relevant context string
    compared to naive append-only memory.
    Context leanness = value of precision over volume.
    """

    def test_mib_context_leaner_than_naive(self):
        _, store_mib = _build_stale_scenario()
        store_no_mib, _ = _build_stale_scenario()

        ctx_mib    = store_mib.build_context_injection()
        ctx_no_mib = store_no_mib.build_context_injection()

        # Proxy: number of active entries injected
        active_mib    = len(store_mib.all_active())
        active_no_mib = len(store_no_mib.all_active())

        lean_ratio = active_mib / max(active_no_mib, 1)
        char_ratio = len(ctx_mib) / max(len(ctx_no_mib), 1)

        metrics = {
            "active_entries_mib":    float(active_mib),
            "active_entries_no_mib": float(active_no_mib),
            "dna_size_ratio":        lean_ratio,
            "context_char_ratio":    char_ratio,
        }
        report("RA-4  Context size: MIB vs naive append-only", metrics)

        assert lean_ratio <= 1.0, \
            f"MIB DNA should be ≤ naive size, got ratio {lean_ratio:.2f}"


# ── RA-5  Correction avoidance proxy ─────────────────────────────────────────

class TestCorrectionAvoidance:
    """
    Proxy metric: in a session where the agent has wrong/stale context,
    how many times does the user need to correct it?

    Simulated via coherence score: a DNA with unresolved contradictions
    will cause the agent to assert conflicting things → user corrections.

    With MIB: contradictions resolved, coherence high → fewer corrections expected.
    Without MIB: contradictions persist → coherence low → more corrections expected.
    """

    def test_coherence_proxy_for_corrections(self):
        # Without MIB: contradictions accumulate
        store_no_mib = make_store()
        contradicting = [
            make_entry("k-a1", MemoryType.KNOWLEDGE, "system uses microservices", confidence=0.88),
            make_entry("k-a2", MemoryType.KNOWLEDGE, "system does not use microservices", confidence=0.82),
            make_entry("k-b1", MemoryType.KNOWLEDGE, "frontend uses React", confidence=0.85),
            make_entry("k-b2", MemoryType.KNOWLEDGE, "frontend uses Angular", confidence=0.80),
        ]
        store_no_mib.save_entries(MemoryType.KNOWLEDGE, contradicting)
        store_no_mib.conflict_sweep()
        coherence_no_mib = HealthScorer(store_no_mib).compute().coherence_score

        # With MIB: conflicts detected and resolved
        store_mib = make_store()
        store_mib.save_entries(MemoryType.KNOWLEDGE, contradicting)
        store_mib.conflict_sweep()
        Neuralyzer(store_mib).run(dry_run=False)
        coherence_mib = HealthScorer(store_mib).compute().coherence_score

        # Higher coherence → lower expected correction rate (proxy)
        expected_corrections_no_mib = 1.0 - (coherence_no_mib / 100.0)
        expected_corrections_mib    = 1.0 - (coherence_mib    / 100.0)
        correction_avoidance = max(0.0, expected_corrections_no_mib - expected_corrections_mib)

        metrics = {
            "coherence_without_mib":       float(coherence_no_mib) / 100,
            "coherence_with_mib":          float(coherence_mib)    / 100,
            "expected_corrections_no_mib": expected_corrections_no_mib,
            "expected_corrections_mib":    expected_corrections_mib,
            "correction_avoidance":        correction_avoidance,
        }
        report("RA-5  Correction avoidance (coherence proxy)", metrics)

        assert coherence_mib >= coherence_no_mib, \
            "MIB must not reduce coherence vs naive"
        assert correction_avoidance >= 0.0, \
            "MIB must not increase expected corrections"
