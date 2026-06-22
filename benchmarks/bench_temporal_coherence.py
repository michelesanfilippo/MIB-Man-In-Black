"""
Benchmark: Temporal Coherence
═══════════════════════════════════════════════════════════════════════════════

Scenario: a user's tech stack evolves over time. MIB must retain the latest
truth and discard or supersede the old one.

Test cases:
  TC-1  MongoDB (2025) → PostgreSQL (2026): migration detection
  TC-2  Spring Boot 2 → Spring Boot 3: version upgrade
  TC-3  Goal written in January, abandoned by March: goal drift detection
  TC-4  Contradictory knowledge in same session: immediate conflict detection
  TC-5  With MIB vs without MIB: stale context injection comparison

Metrics:
  truth_accuracy      % of queries answered with current-state knowledge
  staleness_rate      % of superseded facts still surviving in active DNA
  migration_detected  1 if MIB inferred the migration, 0 otherwise
  conflict_rate       % of contradictions flagged correctly
  without_mib_errors  count of stale facts that would survive without curation
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path
import tempfile

import pytest

from mib.core.models import ArchiveReason, MemoryEntry, MemoryType, SignalType
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from benchmarks.conftest import (
    make_store, make_entry, make_event, age_entries, report,
)


# ── TC-1  MongoDB → PostgreSQL migration ─────────────────────────────────────

class TestDatabaseMigration:
    """
    Seed: MongoDB entry from 2025 (confidence decayed over 8 months).
    New:  PostgreSQL entry from 2026 (fresh, high confidence).
    Expected: MongoDB archived, PostgreSQL survives.
    """

    def _build_store(self) -> MemoryStore:
        store = make_store()

        # 2025 entry: MongoDB, 240 days old → heavily decayed
        mongo = make_entry(
            "k-mongo", MemoryType.KNOWLEDGE,
            "project uses MongoDB as primary database",
            confidence=0.80, days_ago=240,
        )
        store.save_entries(MemoryType.KNOWLEDGE, [mongo])

        # Simulate 240 days of decay
        store.apply_decay()

        # 2026 entry: PostgreSQL, fresh
        pg = make_entry(
            "k-pg", MemoryType.KNOWLEDGE,
            "project migrated to PostgreSQL as primary database",
            confidence=0.85, days_ago=0,
        )
        store.save_entries(MemoryType.KNOWLEDGE, store.by_type(MemoryType.KNOWLEDGE) + [pg])

        # Conflict sweep: the two entries should conflict (same subject, different db)
        store.conflict_sweep()

        return store

    def test_mongodb_confidence_decayed(self):
        store = self._build_store()
        entries = {e.id: e for e in store.by_type(MemoryType.KNOWLEDGE)}
        mongo_conf = entries["k-mongo"].confidence
        pg_conf = entries["k-pg"].confidence

        metrics = {
            "mongodb_confidence_after_decay": mongo_conf,
            "postgresql_confidence":           pg_conf,
            "confidence_gap":                  pg_conf - mongo_conf,
        }
        report("TC-1a  Confidence after 240 days decay", metrics)

        # MongoDB should be significantly weaker than PostgreSQL
        assert pg_conf > mongo_conf, "PostgreSQL should be more confident than decayed MongoDB"
        assert mongo_conf < 0.65, f"MongoDB confidence too high after 240 days: {mongo_conf:.3f}"

    def test_neuralyzer_archives_mongodb(self):
        store = self._build_store()
        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        archived_contents = [r["content"] for r in result["archive"]]
        active_contents   = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]

        truth_accuracy  = sum(1 for c in active_contents  if "PostgreSQL" in c) / max(len(active_contents), 1)
        staleness_rate  = sum(1 for c in active_contents  if "MongoDB"    in c) / max(len(active_contents), 1)
        migration_detected = int(any("MongoDB" in c for c in archived_contents) and
                                 any("PostgreSQL" in c for c in active_contents))

        metrics = {
            "truth_accuracy":    truth_accuracy,
            "staleness_rate":    staleness_rate,
            "migration_detected": float(migration_detected),
        }
        report("TC-1b  Migration detection after Neuralyzation", metrics)

        assert truth_accuracy  == 1.0, "PostgreSQL should be in active DNA"
        assert staleness_rate  == 0.0, "MongoDB should not survive in active DNA"
        assert migration_detected == 1, "Migration should be detectable from archive state"

    def test_conflict_detected_between_databases(self):
        store = self._build_store()
        entries = {e.id: e for e in store.by_type(MemoryType.KNOWLEDGE)}

        mongo_has_conflict = bool(entries["k-mongo"].conflicts_with)
        pg_has_conflict    = bool(entries["k-pg"].conflicts_with)

        metrics = {
            "mongo_conflict_flagged": float(mongo_has_conflict),
            "pg_conflict_flagged":    float(pg_has_conflict),
        }
        report("TC-1c  Conflict detection between DB entries", metrics)

        assert mongo_has_conflict, "MongoDB entry should have a conflict flagged"
        assert pg_has_conflict,    "PostgreSQL entry should have a conflict flagged"

    def test_without_mib_stale_count(self):
        """
        Without MIB (no decay, no Neuralyzation): how many stale facts persist?
        With MIB: stale facts removed. Measures the concrete value of curation.
        """
        # Without MIB: load all entries as-is, no decay applied
        store_no_mib = make_store()
        mongo = make_entry("k-mongo", MemoryType.KNOWLEDGE,
                           "project uses MongoDB as primary database", confidence=0.80, days_ago=240)
        pg    = make_entry("k-pg",    MemoryType.KNOWLEDGE,
                           "project migrated to PostgreSQL as primary database", confidence=0.85)
        store_no_mib.save_entries(MemoryType.KNOWLEDGE, [mongo, pg])
        without_mib_stale = sum(1 for e in store_no_mib.by_type(MemoryType.KNOWLEDGE)
                                if "MongoDB" in e.content)

        # With MIB: decay + neuralyze
        store_mib = self._build_store()
        Neuralyzer(store_mib).run(dry_run=False)
        with_mib_stale = sum(1 for e in store_mib.by_type(MemoryType.KNOWLEDGE)
                             if "MongoDB" in e.content)

        improvement = 1.0 - (with_mib_stale / max(without_mib_stale, 1))

        metrics = {
            "stale_facts_without_mib": float(without_mib_stale),
            "stale_facts_with_mib":    float(with_mib_stale),
            "stale_reduction":         improvement,
        }
        report("TC-1d  MIB vs no-MIB stale fact count", metrics)

        assert without_mib_stale >= 1, "Without MIB, stale MongoDB entry persists"
        assert with_mib_stale    == 0, "With MIB, MongoDB entry should be archived"
        assert improvement       == 1.0


# ── TC-2  Framework version upgrade ──────────────────────────────────────────

class TestVersionUpgrade:
    """
    Spring Boot 2 → Spring Boot 3 upgrade.
    Old entry decays. New entry is fresher and higher confidence.
    """

    def _build_store(self) -> MemoryStore:
        store = make_store()

        sb2 = make_entry("k-sb2", MemoryType.KNOWLEDGE,
                         "project uses Spring Boot 2 as backend framework",
                         confidence=0.85, days_ago=180)
        store.save_entries(MemoryType.KNOWLEDGE, [sb2])
        store.apply_decay()

        sb3 = make_entry("k-sb3", MemoryType.KNOWLEDGE,
                         "project upgraded to Spring Boot 3 as backend framework",
                         confidence=0.88, days_ago=0)
        store.save_entries(MemoryType.KNOWLEDGE, store.by_type(MemoryType.KNOWLEDGE) + [sb3])
        store.conflict_sweep()
        return store

    def test_version_upgrade_resolved(self):
        store = self._build_store()
        n = Neuralyzer(store)
        n.run(dry_run=False)

        active = [e.content for e in store.by_type(MemoryType.KNOWLEDGE)]
        sb2_survives = any("Spring Boot 2" in c for c in active)
        sb3_survives = any("Spring Boot 3" in c for c in active)

        metrics = {
            "old_version_archived": float(not sb2_survives),
            "new_version_active":   float(sb3_survives),
            "version_truth_score":  float(sb3_survives and not sb2_survives),
        }
        report("TC-2  Spring Boot version upgrade", metrics)

        assert not sb2_survives, "Spring Boot 2 should be archived after upgrade"
        assert sb3_survives,     "Spring Boot 3 should remain active"


# ── TC-3  Goal drift detection ────────────────────────────────────────────────

class TestGoalDrift:
    """
    Goal A written in January (days_ago=150), never reinforced → decays.
    Goal B written recently → survives.
    MIB should archive the drifted goal.
    """

    def _build_store(self) -> MemoryStore:
        from datetime import date as _date
        store = make_store()

        old_goal = make_entry(
            "g-old", MemoryType.GOAL,
            "migrate all services to Kubernetes by end of Q1",
            confidence=0.75, days_ago=150,
        )
        # New goal: last_reinforced = today so it does NOT decay
        new_goal = MemoryEntry(
            id="g-new",
            type=MemoryType.GOAL,
            content="deliver API gateway feature for upcoming release",
            confidence=0.80,
            created_at=_date.today(),
            last_reinforced=_date.today(),
        )
        store.save_entries(MemoryType.GOAL, [old_goal, new_goal])
        store.apply_decay()
        return store

    def test_old_goal_decays_below_threshold(self):
        store = self._build_store()
        entries = {e.id: e for e in store.by_type(MemoryType.GOAL)}

        old_conf = entries["g-old"].confidence
        new_conf = entries["g-new"].confidence

        from mib.core.models import CONFIDENCE_MIN
        min_goal = CONFIDENCE_MIN[MemoryType.GOAL]

        metrics = {
            "old_goal_confidence":    old_conf,
            "new_goal_confidence":    new_conf,
            "old_below_threshold":    float(old_conf < min_goal),
            "goal_threshold":         min_goal,
        }
        report("TC-3a  Goal decay after 150 days", metrics)

        assert old_conf < min_goal, f"Old goal should decay below {min_goal}, got {old_conf:.4f}"
        assert new_conf > old_conf, "New goal should be more confident than old"

    def test_neuralyzer_archives_drifted_goal(self):
        store = self._build_store()
        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        active_goals    = [e.content for e in store.by_type(MemoryType.GOAL)]
        archived_goals  = [r["content"] for r in result["archive"]
                           if r.get("type") == "goal" or
                              any("goal" in str(v) for v in r.values())]

        old_archived = any("Kubernetes" in c for c in
                           [r["content"] for r in result["archive"]])
        new_active   = any("API gateway" in c for c in active_goals)

        metrics = {
            "drifted_goal_archived":  float(old_archived),
            "current_goal_active":    float(new_active),
            "goal_drift_score":       float(old_archived and new_active),
        }
        report("TC-3b  Goal drift detection", metrics)

        assert old_archived, "Drifted goal should be archived"
        assert new_active,   "Current goal should remain active"


# ── TC-4  Same-session immediate conflict ─────────────────────────────────────

class TestImmediateConflict:
    """
    Two contradictory facts arrive in the same session.
    conflict_sweep must detect them immediately.
    """

    def test_same_session_conflict_detected(self):
        store = make_store()
        a = make_entry("k1", MemoryType.KNOWLEDGE, "team uses Kafka for event streaming")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "team does not use Kafka")
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])

        store.conflict_sweep()

        entries = {e.id: e for e in store.by_type(MemoryType.KNOWLEDGE)}
        a_flagged = bool(entries["k1"].conflicts_with)
        b_flagged = bool(entries["k2"].conflicts_with)

        conflict_rate = (float(a_flagged) + float(b_flagged)) / 2.0

        metrics = {
            "entry_a_flagged":  float(a_flagged),
            "entry_b_flagged":  float(b_flagged),
            "conflict_rate":    conflict_rate,
        }
        report("TC-4  Same-session immediate conflict", metrics)

        assert conflict_rate == 1.0, "Both entries of a direct contradiction must be flagged"

    def test_conflict_survivor_wins_by_confidence(self):
        store = make_store()
        winner = make_entry("k-win", MemoryType.KNOWLEDGE,
                            "team uses PostgreSQL", confidence=0.90)
        loser  = make_entry("k-los", MemoryType.KNOWLEDGE,
                            "team does not use PostgreSQL", confidence=0.65)
        store.save_entries(MemoryType.KNOWLEDGE, [winner, loser])
        store.conflict_sweep()

        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        archived_ids = {r["id"] for r in result["archive"]}
        active_ids   = {e.id for e in store.by_type(MemoryType.KNOWLEDGE)}

        metrics = {
            "winner_survived": float("k-win" in active_ids),
            "loser_archived":  float("k-los" in archived_ids),
            "resolution_accuracy": float("k-win" in active_ids and "k-los" in archived_ids),
        }
        report("TC-4b  Conflict survivor selection", metrics)

        assert "k-win" in active_ids,   "High-confidence entry should survive"
        assert "k-los" in archived_ids, "Low-confidence entry should be archived"


# ── TC-5  Coherence score over time ───────────────────────────────────────────

class TestCoherenceOverTime:
    """
    As contradictions accumulate, coherence drops.
    After Neuralyzation, coherence recovers.
    Demonstrates the MIB health maintenance cycle.
    """

    def test_coherence_degrades_with_conflicts(self):
        from mib.health.scorer import HealthScorer

        store = make_store()

        # Pristine: no conflicts
        entries = [
            make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"unique knowledge item {i}")
            for i in range(10)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)
        coherence_clean = HealthScorer(store).compute().coherence_score

        # Inject conflicting pairs
        conflicting = [
            make_entry("k-c1", MemoryType.KNOWLEDGE, "system uses React", confidence=0.85),
            make_entry("k-c2", MemoryType.KNOWLEDGE, "system uses Angular", confidence=0.82),
            make_entry("k-c3", MemoryType.KNOWLEDGE, "database is PostgreSQL", confidence=0.80),
            make_entry("k-c4", MemoryType.KNOWLEDGE, "database is not PostgreSQL", confidence=0.78),
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries + conflicting)
        store.conflict_sweep()
        coherence_dirty = HealthScorer(store).compute().coherence_score

        # Neuralyze to resolve
        Neuralyzer(store).run(dry_run=False)
        coherence_after = HealthScorer(store).compute().coherence_score

        improvement = (coherence_after - coherence_dirty) / max(coherence_clean - coherence_dirty, 1)

        metrics = {
            "coherence_clean":        float(coherence_clean) / 100,
            "coherence_with_conflicts": float(coherence_dirty) / 100,
            "coherence_after_neuralyze": float(coherence_after) / 100,
            "coherence_recovery_ratio": max(0.0, improvement),
        }
        report("TC-5  Coherence lifecycle (clean → dirty → recovered)", metrics)

        assert coherence_dirty < coherence_clean, "Conflicts must degrade coherence"
        assert coherence_after >= coherence_dirty, "Neuralyzation must not worsen coherence"
