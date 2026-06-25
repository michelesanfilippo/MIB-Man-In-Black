"""
Tests for Fase 2 — Performance:
  F2-I1: MemoryStore session cache (begin/end_session)
  F2-I2: evaluate_promotions skip-save + promotion threshold correctness
  F2-I4: growth_velocity ricalibrata con percentile
"""
from __future__ import annotations
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from mib.core.models import MemoryEntry, MemoryType, ConflictRef
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from tests.conftest import make_entry


# ── F2-I1: session cache ──────────────────────────────────────────────────────

class TestSessionCache:

    def test_by_type_uses_cache_when_active(self, tmp_path):
        store = MemoryStore(tmp_path)
        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "test", 0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        store.begin_session()
        # Modify disk directly — cache should NOT reflect this
        disk_data = [make_entry("k-2", MemoryType.KNOWLEDGE, "injected", 0.70).model_dump(mode="json")]
        (tmp_path / "knowledge.yaml").write_text(yaml.dump(disk_data), encoding="utf-8")

        result = store.by_type(MemoryType.KNOWLEDGE)
        store.end_session()

        ids = [e.id for e in result]
        assert "k-1" in ids, "Cache should return original entry, not disk-injected one"
        assert "k-2" not in ids

    def test_save_entries_updates_cache(self, tmp_path):
        store = MemoryStore(tmp_path)
        store.begin_session()

        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "original", 0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # Cache should reflect the save immediately
        cached = store.by_type(MemoryType.KNOWLEDGE)
        store.end_session()

        assert len(cached) == 1
        assert cached[0].id == "k-1"

    def test_all_active_aggregates_cache(self, tmp_path):
        store = MemoryStore(tmp_path)
        store.save_entries(MemoryType.KNOWLEDGE,   [make_entry("k-1", MemoryType.KNOWLEDGE,   "k", 0.80)])
        store.save_entries(MemoryType.PREFERENCE,  [make_entry("p-1", MemoryType.PREFERENCE,  "p", 0.75)])
        store.save_entries(MemoryType.FACT,        [make_entry("f-1", MemoryType.FACT,        "f", 0.85)])

        store.begin_session()
        all_entries = store.all_active()
        store.end_session()

        ids = {e.id for e in all_entries}
        assert {"k-1", "p-1", "f-1"} <= ids

    def test_cache_cleared_after_end_session(self, tmp_path):
        store = MemoryStore(tmp_path)
        store.begin_session()
        assert store._cache is not None
        store.end_session()
        assert store._cache is None

    def test_cache_mutation_does_not_corrupt_store(self, tmp_path):
        """Mutating the list returned by by_type() must not corrupt the cache."""
        store = MemoryStore(tmp_path)
        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "original", 0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        store.begin_session()
        result = store.by_type(MemoryType.KNOWLEDGE)
        result.append(make_entry("injected", MemoryType.KNOWLEDGE, "injected", 0.50))

        # The cache should still have 1 entry
        cached = store.by_type(MemoryType.KNOWLEDGE)
        store.end_session()

        assert len(cached) == 1, "Caller mutation of returned list must not affect cache"

    def test_no_cache_outside_session(self, tmp_path):
        """Without begin_session, every call reads from disk."""
        store = MemoryStore(tmp_path)
        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "original", 0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # Overwrite disk directly
        new_data = [make_entry("k-2", MemoryType.KNOWLEDGE, "new", 0.70).model_dump(mode="json")]
        (tmp_path / "knowledge.yaml").write_text(yaml.dump(new_data), encoding="utf-8")

        result = store.by_type(MemoryType.KNOWLEDGE)
        assert result[0].id == "k-2", "Without cache, store must read updated disk"

    def test_begin_session_preloads_all_types(self, tmp_path):
        store = MemoryStore(tmp_path)
        for mt in MemoryType:
            store.save_entries(mt, [make_entry(f"{mt.value[:3]}-1", mt, "x", 0.80)])

        store.begin_session()
        # Cache must have an entry for every type
        for mt in MemoryType:
            assert mt in store._cache
        store.end_session()


# ── F2-I2: evaluate_promotions skip-save + threshold correctness ──────────────

class TestEvaluatePromotions:

    def test_evaluate_promotions_skips_write_on_empty_store(self, tmp_path):
        """No YAML files should be written if all types are empty."""
        store = MemoryStore(tmp_path)
        before_mtimes = {
            f: f.stat().st_mtime
            for f in tmp_path.glob("*.yaml")
        }
        store.evaluate_promotions()
        after_mtimes = {
            f: f.stat().st_mtime
            for f in tmp_path.glob("*.yaml")
        }
        # mtime should be unchanged (no writes)
        for f, before in before_mtimes.items():
            assert after_mtimes.get(f, before) == before

    def test_promotion_increments_level(self, tmp_path):
        store = MemoryStore(tmp_path)
        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "test", 0.85, promotion_level_since=3)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        store.evaluate_promotions()

        reloaded = store.by_type(MemoryType.KNOWLEDGE)[0]
        assert reloaded.promotion_level_since == 4

    def test_promotion_threshold_respected(self, tmp_path):
        """
        knowledge entry, conf=0.85, promotion_level_since=3 after 1 evaluate_promotions call
        (simulates 4 total sessions) → eligible for promotion to pattern (min_sessions=4).
        """
        store = MemoryStore(tmp_path)
        entry = make_entry("k-promo", MemoryType.KNOWLEDGE, "always reviews PRs", 0.85,
                           promotion_level_since=3)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # One more session bump
        store.evaluate_promotions()

        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        assert len(result["promote"]) == 1
        assert result["promote"][0]["to_type"] == "pattern"


# ── F2-I4: growth_velocity with percentile calibration ───────────────────────

class TestGrowthVelocityCalibration:

    def test_growth_velocity_uses_fallback_without_calibration(self, tmp_path):
        store = MemoryStore(tmp_path)
        # Write 10 entries growing by 5 each session
        counts = [i * 5 for i in range(10)]
        import yaml as _yaml
        (tmp_path / "telemetry" / "session_counts.yaml").write_text(
            _yaml.dump(counts), encoding="utf-8"
        )
        # Default fallback normaliser = 10.0
        velocity = store.growth_velocity()
        assert 0.0 <= velocity <= 1.0

    def test_recalibrate_computes_p90(self, tmp_path):
        store = MemoryStore(tmp_path)
        import yaml as _yaml
        # 20 sessions with delta=5, 1 spike at delta=50
        counts = [0]
        for i in range(19):
            counts.append(counts[-1] + 5)
        counts.append(counts[-1] + 50)  # spike
        (tmp_path / "telemetry" / "session_counts.yaml").write_text(
            _yaml.dump(counts), encoding="utf-8"
        )

        p90 = store.recalibrate_growth()

        assert p90 > 0
        cal_path = tmp_path / "telemetry" / "growth_calibration.yaml"
        assert cal_path.exists()
        data = _yaml.safe_load(cal_path.read_text())
        assert data["p90"] == p90

    def test_growth_velocity_normalised_after_calibration(self, tmp_path):
        store = MemoryStore(tmp_path)
        import yaml as _yaml
        # All deltas = 5, so p90 ≈ 5, velocity for recent avg 5 should be ~1.0
        counts = [i * 5 for i in range(20)]
        (tmp_path / "telemetry" / "session_counts.yaml").write_text(
            _yaml.dump(counts), encoding="utf-8"
        )
        store.recalibrate_growth()
        velocity = store.growth_velocity()
        # avg delta = 5, p90 ≈ 5 → velocity ≈ 1.0 (capped)
        assert velocity <= 1.0
        assert velocity > 0.5, f"Expected velocity > 0.5, got {velocity}"

    def test_recalibrate_skips_when_insufficient_data(self, tmp_path):
        store = MemoryStore(tmp_path)
        import yaml as _yaml
        (tmp_path / "telemetry" / "session_counts.yaml").write_text(
            _yaml.dump([0, 5, 10]), encoding="utf-8"
        )
        p90 = store.recalibrate_growth()
        assert p90 == 10.0  # fallback — not enough data
