"""
Tests for Fase 4 — Signal quality:
  F4-I1: conflict detector (heuristic + embedding interface)
  F4-I2: identity axes injection
  F4-I3: shadow hold randomised + seed persistence
  F4-I4: promotion_level_since not incremented for same-session entries
  F4-I5: recall triggers cleanup (stop_words, len cutoff, cap)
"""
from __future__ import annotations
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import yaml

from mib.config import MibConfig, reload_config
from mib.conflict.detector import (
    HeuristicConflictDetector,
    EmbeddingConflictDetector,
    get_detector,
)
from mib.core.models import (
    ConflictRef, MemoryEntry, MemoryType, SignalType, Event,
)
from mib.memory.store import MemoryStore, _add_conflict
from mib.neuralyzer.neuralyzer import Neuralyzer
from tests.conftest import make_entry, make_event, null_llm


# ── F4-I1: conflict detector ─────────────────────────────────────────────────

class TestHeuristicConflictDetector:
    det = HeuristicConflictDetector()

    def test_negation_flip_detected(self):
        a = make_entry("k1", MemoryType.KNOWLEDGE, "project uses PostgreSQL for persistence")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "project does not use PostgreSQL")
        assert self.det.conflicts(a, b) is True

    def test_exclusive_tech_detected(self):
        a = make_entry("k1", MemoryType.KNOWLEDGE, "frontend uses React")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular")
        assert self.det.conflicts(a, b) is True

    def test_non_conflicting_same_topic(self):
        a = make_entry("k1", MemoryType.KNOWLEDGE, "user uses Java 21 for backend")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "user uses Java 21 in production")
        assert self.det.conflicts(a, b) is False

    def test_already_flagged_not_re_added(self):
        a = make_entry("k1", MemoryType.KNOWLEDGE, "frontend uses React")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular")
        a.conflicts_with = [ConflictRef(id=b.id, content=b.content, conflict_type="heuristic")]
        assert self.det.conflicts(a, b) is False


class TestEmbeddingConflictDetector:
    """Tests for EmbeddingConflictDetector — mocked to avoid loading real model."""

    def _make_detector_with_mock_embed(self, sim: float, neg_a: bool = False, neg_b: bool = False):
        """
        Return a detector that yields a fixed cosine similarity.
        neg_a/neg_b control whether "not" appears in the entry content.
        """
        det = EmbeddingConflictDetector()
        import numpy as np
        dummy = np.array([1.0])

        def mock_embed(text):
            return dummy

        def mock_cosine(a, b):
            return sim

        return det, mock_embed, mock_cosine

    def _patch_embedder(self, sim: float):
        """Context manager patches for embed/cosine_similarity inside detector."""
        # Use a plain list as a dummy embedding — no numpy required
        dummy = [1.0]
        embed_mock = patch("mib.conflict.detector.embed", return_value=dummy)
        cosine_mock = patch("mib.conflict.detector.cosine_similarity", return_value=sim)
        return embed_mock, cosine_mock

    def test_high_sim_plus_negation_is_conflict(self):
        det = EmbeddingConflictDetector()
        a = make_entry("k1", MemoryType.KNOWLEDGE, "project uses PostgreSQL for persistence")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "project does not use PostgreSQL")
        em, cm = self._patch_embedder(0.85)
        with em, cm:
            result = det.conflicts(a, b)
        assert result is True

    def test_high_sim_no_negation_no_excl_tech_is_not_conflict(self):
        det = EmbeddingConflictDetector()
        a = make_entry("k1", MemoryType.KNOWLEDGE, "user prefers clean architecture")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "user prefers readable architecture")
        em, cm = self._patch_embedder(0.92)
        with em, cm:
            result = det.conflicts(a, b)
        assert result is False

    def test_low_sim_never_conflicts(self):
        det = EmbeddingConflictDetector()
        a = make_entry("k1", MemoryType.KNOWLEDGE, "project uses Kafka")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "user prefers short methods")
        em, cm = self._patch_embedder(0.20)
        with em, cm:
            result = det.conflicts(a, b)
        assert result is False

    def test_embedding_fallback_to_heuristic_on_import_error(self):
        """If sentence-transformers is unavailable, EmbeddingConflictDetector falls back."""
        det = EmbeddingConflictDetector()
        a = make_entry("k1", MemoryType.KNOWLEDGE, "frontend uses React")
        b = make_entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular")
        # When embed raises ImportError, falls back to _entries_conflict (heuristic)
        with patch("mib.conflict.detector.embed", side_effect=ImportError("no st")):
            result = det.conflicts(a, b)
        assert result is True


class TestGetDetector:

    def test_heuristic_strategy_returns_heuristic(self):
        cfg = MibConfig(conflict_strategy="heuristic")
        with patch("mib.conflict.detector.load_config", return_value=cfg):
            det = get_detector()
        assert isinstance(det, HeuristicConflictDetector)

    def test_embedding_strategy_fallback_when_unavailable(self):
        cfg = MibConfig(conflict_strategy="embedding")
        with patch("mib.conflict.detector.load_config", return_value=cfg), \
             patch("mib.conflict.detector.is_available", return_value=False):
            det = get_detector()
        assert isinstance(det, HeuristicConflictDetector)

    def test_embedding_strategy_returns_embedding_when_available(self):
        cfg = MibConfig(conflict_strategy="embedding")
        with patch("mib.conflict.detector.load_config", return_value=cfg), \
             patch("mib.conflict.detector.is_available", return_value=True):
            det = get_detector()
        assert isinstance(det, EmbeddingConflictDetector)

    def test_conflict_sweep_uses_detector(self, tmp_path):
        """conflict_sweep should call the configured detector, not _entries_conflict directly."""
        store = MemoryStore(tmp_path)
        a = make_entry("k1", MemoryType.KNOWLEDGE, "frontend uses React", 0.85)
        b = make_entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular", 0.85)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])

        call_log = []

        class SpyDetector:
            def conflicts(self, x, y):
                call_log.append((x.id, y.id))
                return False

        with patch("mib.memory.store.get_detector", return_value=SpyDetector()):
            store.conflict_sweep()

        assert len(call_log) > 0, "conflict_sweep must delegate to get_detector()"


# ── F4-I2: identity axes injection ──────────────────────────────────────────

class TestIdentityAxesInjection:

    def test_axes_not_injected_by_default(self, tmp_path):
        store = MemoryStore(tmp_path)
        axes_data = {"technical": {"content": "Java backend dev", "confidence": 0.90}}
        (tmp_path / "identity_axes.yaml").write_text(
            yaml.dump(axes_data), encoding="utf-8"
        )
        cfg = MibConfig(inject_identity_axes=False)
        with patch("mib.memory.store._load_config", return_value=cfg):
            ctx = store.build_context_injection()
        assert "[IDENTITY_AXES]" not in ctx

    def test_axes_injected_when_flag_on(self, tmp_path):
        store = MemoryStore(tmp_path)
        axes_data = {"technical": {"content": "Java backend dev", "confidence": 0.90}}
        (tmp_path / "identity_axes.yaml").write_text(
            yaml.dump(axes_data), encoding="utf-8"
        )
        cfg = MibConfig(inject_identity_axes=True)
        with patch("mib.memory.store._load_config", return_value=cfg):
            ctx = store.build_context_injection()
        assert "[IDENTITY_AXES]" in ctx
        assert "Java backend dev" in ctx

    def test_axes_low_confidence_not_injected(self, tmp_path):
        store = MemoryStore(tmp_path)
        axes_data = {
            "technical": {"content": "vague thing", "confidence": 0.30},
            "domain": {"content": "insurance domain", "confidence": 0.85},
        }
        (tmp_path / "identity_axes.yaml").write_text(
            yaml.dump(axes_data), encoding="utf-8"
        )
        cfg = MibConfig(inject_identity_axes=True)
        with patch("mib.memory.store._load_config", return_value=cfg):
            ctx = store.build_context_injection()
        assert "vague thing" not in ctx
        assert "insurance domain" in ctx

    def test_axes_missing_file_no_crash(self, tmp_path):
        store = MemoryStore(tmp_path)
        cfg = MibConfig(inject_identity_axes=True)
        with patch("mib.memory.store._load_config", return_value=cfg):
            ctx = store.build_context_injection()
        assert "<MIB_DNA>" in ctx  # should still produce valid output

    def test_axes_respect_token_budget(self, tmp_path):
        store = MemoryStore(tmp_path)
        # Large axes content
        axes_data = {f"ax{i}": {"content": "x" * 200, "confidence": 0.90} for i in range(30)}
        (tmp_path / "identity_axes.yaml").write_text(
            yaml.dump(axes_data), encoding="utf-8"
        )
        cfg = MibConfig(inject_identity_axes=True)
        with patch("mib.memory.store._load_config", return_value=cfg):
            ctx = store.build_context_injection(token_budget_chars=300)
        assert len(ctx) <= 300 + 100  # stays within budget (small overshoot ok for tags)


# ── F4-I3: shadow hold randomised ────────────────────────────────────────────

class TestShadowHoldRandomised:

    def test_shadow_hold_approximately_10_percent(self, tmp_path):
        """1000 archive decisions should yield shadow_hold ratio ∈ [0.07, 0.13]."""
        store = MemoryStore(tmp_path)
        neuralyzer = Neuralyzer(store)

        entries = [
            make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"entry {i}", 0.40)
            for i in range(1000)
        ]
        archive_list = [(e, None) for e in entries]

        result = neuralyzer._apply_shadow_hold(archive_list)
        shadow_count = sum(1 for e, _ in result if e.shadow_hold)
        ratio = shadow_count / len(result)

        assert 0.07 <= ratio <= 0.13, f"shadow_hold ratio {ratio:.3f} outside [0.07, 0.13]"

    def test_shadow_hold_is_reproducible_same_seed(self, tmp_path):
        store = MemoryStore(tmp_path)
        neuralyzer = Neuralyzer(store)

        entries = [make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"e{i}", 0.40) for i in range(50)]
        archive_list = [(e, None) for e in entries]

        # First run — note which are shadow
        with patch.object(store, "_total_sessions_logged", return_value=42), \
             patch.object(store, "append_shadow_seed"):
            result1 = neuralyzer._apply_shadow_hold(
                [(make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"e{i}", 0.40), None) for i in range(50)]
            )
            result2 = neuralyzer._apply_shadow_hold(
                [(make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"e{i}", 0.40), None) for i in range(50)]
            )

        flags1 = [e.shadow_hold for e, _ in result1]
        flags2 = [e.shadow_hold for e, _ in result2]
        assert flags1 == flags2, "Same seed must produce same shadow_hold pattern"

    def test_shadow_seed_persisted(self, tmp_path):
        store = MemoryStore(tmp_path)
        neuralyzer = Neuralyzer(store)

        entries = [make_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"e{i}", 0.40) for i in range(10)]
        archive_list = [(e, None) for e in entries]

        with patch.object(store, "_total_sessions_logged", return_value=7):
            neuralyzer._apply_shadow_hold(archive_list)

        seeds_path = tmp_path / "telemetry" / "shadow_seeds.yaml"
        assert seeds_path.exists()
        seeds = yaml.safe_load(seeds_path.read_text())
        assert any(s["seed"] == 7 for s in seeds)


# ── F4-I4: promotion_level_since fix ─────────────────────────────────────────

class TestPromotionLevelSinceNewEntries:

    def test_new_entry_stays_at_zero_after_session_end(self, tmp_path):
        """
        An entry ingested in a session should have promotion_level_since=0
        after that same session_end (not 1).
        """
        from mib.core.engine import MIB
        mib = MIB(agent="test", base_dir=tmp_path, llm_client=null_llm())

        events = [make_event("ev-1", MemoryType.KNOWLEDGE, "project uses Kafka")]
        mib.session_end(events=events, session_transcript="")

        entries = mib.store.by_type(MemoryType.KNOWLEDGE)
        assert len(entries) == 1
        assert entries[0].promotion_level_since == 0, (
            "Entry created in this session must NOT be incremented by evaluate_promotions"
        )

    def test_existing_entry_increments_normally(self, tmp_path):
        """
        An entry that existed before this session should still be incremented.
        """
        store = MemoryStore(tmp_path)
        # Simulate entry from a previous session (ingested_session=0, current=1)
        entry = make_entry("k-old", MemoryType.KNOWLEDGE, "existing knowledge", 0.80,
                           promotion_level_since=2)
        entry.ingested_session = 0  # previous session
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # Simulate current session count = 1
        with patch.object(store, "_total_sessions_logged", return_value=1):
            store.evaluate_promotions()

        reloaded = store.by_type(MemoryType.KNOWLEDGE)[0]
        assert reloaded.promotion_level_since == 3

    def test_legacy_entry_without_ingested_session_increments(self, tmp_path):
        """
        Legacy entries (ingested_session=None) should still be incremented
        for backwards compatibility.
        """
        store = MemoryStore(tmp_path)
        entry = make_entry("k-legacy", MemoryType.KNOWLEDGE, "legacy knowledge", 0.80,
                           promotion_level_since=1)
        # ingested_session defaults to None
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        store.evaluate_promotions()

        reloaded = store.by_type(MemoryType.KNOWLEDGE)[0]
        assert reloaded.promotion_level_since == 2


# ── F4-I5: recall triggers cleanup ───────────────────────────────────────────

class TestRecallTriggersCleanup:

    def test_user_and_uses_not_in_triggers(self):
        content = "user uses java 21 in production environment"
        triggers = MemoryStore._extract_triggers(content)
        assert "user" not in triggers
        assert "uses" not in triggers

    def test_meaningful_keywords_present(self):
        content = "user uses java 21 in production environment"
        triggers = MemoryStore._extract_triggers(content)
        assert "java" in triggers
        assert "production" in triggers
        assert "environment" in triggers

    def test_short_words_filtered_out(self):
        content = "use the tool for code and java framework"
        triggers = MemoryStore._extract_triggers(content)
        # stop words / generic terms should be absent
        for noise in ["the", "for", "and", "tool", "code"]:
            assert noise not in triggers

    def test_cap_is_8(self):
        content = "spring boot oracle kafka docker kubernetes ibmmq postgresql microservices"
        triggers = MemoryStore._extract_triggers(content)
        assert len(triggers) <= 8

    def test_italian_stop_words_excluded(self):
        content = "il progetto utilizza spring boot della versione recente"
        triggers = MemoryStore._extract_triggers(content)
        for italian_stop in ["il", "della"]:
            assert italian_stop not in triggers

    def test_recall_with_cleaned_triggers(self, tmp_path):
        """active_recall must find archived entries via meaningful triggers, not noise."""
        store = MemoryStore(tmp_path)
        entry = make_entry("k-1", MemoryType.KNOWLEDGE, "project uses kafka streaming pipeline", 0.80)
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        # Archive it
        from mib.core.models import ArchiveReason
        store.archive_entry(entry, ArchiveReason.LOW_CONFIDENCE)

        # Topic with meaningful word overlap
        recalled = store.active_recall("kafka event streaming")
        assert len(recalled) == 1

        # Topic with only noise words should NOT match
        not_recalled = store.active_recall("user uses project code")
        assert len(not_recalled) == 0
