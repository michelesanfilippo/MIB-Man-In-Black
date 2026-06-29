"""
Tests for features introduced in the second improvement pass:

  1. Coherence severity weighting (identity conflict > knowledge conflict)
  2. Context injection hierarchy (identity first, goals last)
  3. Context injection token budget cap
  4. Context injection shows confidence + session count
  5. Conflict tiebreaker by created_at when gap < 0.10
  6. mib_learn adaptive acceleration (WEIGHT_DELTA_ACCEL after 3 consecutive)
  7. auto_reinforce: LLM-matched entries get reinforced at SessionEnd
  8. semantic_recall: LLM-matched archive entries returned at SessionStart
"""
from __future__ import annotations
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mib.core.engine import MIB
from mib.core.models import (
    ConflictRef, ConflictResolution, MemoryEntry, MemoryType,
    CONFIDENCE_MIN,
)
from mib.health.scorer import HealthScorer
from mib.learn.mib_learn import MibLearn, WEIGHT_DELTA, WEIGHT_DELTA_ACCEL
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from mib.trigger.scorer import TriggerScorer


# ── Helpers ───────────────────────────────────────────────────────────────────

def _store() -> MemoryStore:
    return MemoryStore(Path(tempfile.mkdtemp()))


def _entry(
    eid: str,
    mem_type: MemoryType,
    content: str,
    confidence: float = 0.80,
    days_old: int = 0,
    promotion_level_since: int = 0,
) -> MemoryEntry:
    today = date.today()
    return MemoryEntry(
        id=eid,
        type=mem_type,
        content=content,
        confidence=confidence,
        created_at=today - timedelta(days=days_old),
        last_reinforced=today - timedelta(days=days_old),
        promotion_level_since=promotion_level_since,
    )


def _conflicted_pair(
    store: MemoryStore,
    mem_type: MemoryType,
    content_a: str,
    content_b: str,
    conf_a: float = 0.88,
    conf_b: float = 0.82,
    id_prefix: str = "x",
) -> tuple[MemoryEntry, MemoryEntry]:
    a = _entry(f"{id_prefix}-a", mem_type, content_a, conf_a)
    b = _entry(f"{id_prefix}-b", mem_type, content_b, conf_b)
    a.conflicts_with = [ConflictRef(id=b.id, content=b.content, conflict_type="heuristic")]
    b.conflicts_with = [ConflictRef(id=a.id, content=a.content, conflict_type="heuristic")]
    store.save_entries(mem_type, [a, b])
    return a, b


def _llm_returning(payload) -> MagicMock:
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = json.dumps(payload)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    return llm


# ════════════════════════════════════════════════════════════════════════════
# 1. Severity-weighted coherence
# ════════════════════════════════════════════════════════════════════════════

class TestCoherenceSeverityWeighting:

    def test_identity_conflict_lowers_coherence_more_than_knowledge(self):
        """
        One conflicting identity pair must drop coherence further than
        one conflicting knowledge pair at the same confidence levels.
        """
        store_id = _store()
        _conflicted_pair(store_id, MemoryType.IDENTITY,
                         "user is a backend developer",
                         "user is a frontend developer",
                         id_prefix="id")
        coherence_id = HealthScorer(store_id).compute().coherence_score

        store_kn = _store()
        _conflicted_pair(store_kn, MemoryType.KNOWLEDGE,
                         "project uses Kafka for messaging",
                         "project does not use Kafka",
                         id_prefix="kn")
        coherence_kn = HealthScorer(store_kn).compute().coherence_score

        assert coherence_id < coherence_kn, (
            f"Identity conflict should hurt coherence more than knowledge conflict "
            f"but got identity={coherence_id}, knowledge={coherence_kn}"
        )

    def test_value_conflict_ranks_between_identity_and_knowledge(self):
        store_val = _store()
        _conflicted_pair(store_val, MemoryType.VALUE,
                         "quality over velocity",
                         "velocity over quality",
                         id_prefix="val")
        coherence_val = HealthScorer(store_val).compute().coherence_score

        store_kn = _store()
        _conflicted_pair(store_kn, MemoryType.KNOWLEDGE,
                         "project uses Kafka",
                         "project does not use Kafka",
                         id_prefix="kn2")
        coherence_kn = HealthScorer(store_kn).compute().coherence_score

        # value (severity 2.5) > knowledge (severity 1.0) → lower coherence
        assert coherence_val < coherence_kn

    def test_no_conflict_keeps_coherence_100(self):
        store = _store()
        store.save_entries(MemoryType.IDENTITY, [
            _entry("id-1", MemoryType.IDENTITY, "user is a Java developer", 0.92),
            _entry("id-2", MemoryType.IDENTITY, "user works in insurance domain", 0.88),
        ])
        assert HealthScorer(store).compute().coherence_score == 100


# ════════════════════════════════════════════════════════════════════════════
# 2. Context injection ordering
# ════════════════════════════════════════════════════════════════════════════

class TestContextInjectionOrdering:

    def test_identity_appears_before_knowledge(self):
        store = _store()
        store.save_entries(MemoryType.KNOWLEDGE, [
            _entry("k-1", MemoryType.KNOWLEDGE, "project uses IBM MQ", 0.85),
        ])
        store.save_entries(MemoryType.IDENTITY, [
            _entry("id-1", MemoryType.IDENTITY, "user is a senior Java developer", 0.92),
        ])
        ctx = store.build_context_injection()
        assert ctx.index("[IDENTITY]") < ctx.index("[KNOWLEDGE]"), \
            "IDENTITY section must appear before KNOWLEDGE in injected context"

    def test_goals_appear_last(self):
        store = _store()
        for mem_type, content in [
            (MemoryType.IDENTITY,   "user is a backend developer"),
            (MemoryType.KNOWLEDGE,  "project uses Spring Boot"),
            (MemoryType.PREFERENCE, "user prefers short methods"),
            (MemoryType.GOAL,       "ship v1 by end of Q2"),
        ]:
            store.save_entries(mem_type, [
                _entry(f"{mem_type.value}-1", mem_type, content, 0.85)
            ])
        ctx = store.build_context_injection()
        goal_idx = ctx.index("[GOAL]")
        for section in ["[IDENTITY]", "[KNOWLEDGE]", "[PREFERENCE]"]:
            assert ctx.index(section) < goal_idx, \
                f"{section} must appear before [GOAL]"

    def test_within_type_sorted_by_confidence(self):
        store = _store()
        store.save_entries(MemoryType.KNOWLEDGE, [
            _entry("k-low",  MemoryType.KNOWLEDGE, "low confidence fact",  0.55),
            _entry("k-high", MemoryType.KNOWLEDGE, "high confidence fact", 0.90),
            _entry("k-mid",  MemoryType.KNOWLEDGE, "mid confidence fact",  0.72),
        ])
        ctx = store.build_context_injection()
        assert ctx.index("high confidence fact") < ctx.index("mid confidence fact")
        assert ctx.index("mid confidence fact")  < ctx.index("low confidence fact")


# ════════════════════════════════════════════════════════════════════════════
# 3. Token budget cap
# ════════════════════════════════════════════════════════════════════════════

class TestContextTokenBudget:

    def test_budget_caps_output_size(self):
        store = _store()
        # Flood the store with entries that would far exceed budget
        entries = [
            _entry(f"k-{i}", MemoryType.KNOWLEDGE,
                   f"architectural decision number {i}: the team chose technology stack {i}",
                   confidence=0.80)
            for i in range(80)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)

        budget = 1000  # very tight budget
        ctx = store.build_context_injection(token_budget_chars=budget)

        assert len(ctx) <= budget + 200, \
            f"Output ({len(ctx)} chars) should be close to budget ({budget} chars)"

    def test_default_budget_allows_high_priority_types(self):
        """High-priority types (identity, constraint) must always fit within default budget."""
        store = _store()
        store.save_entries(MemoryType.IDENTITY, [
            _entry("id-1", MemoryType.IDENTITY, "user is a senior Java backend developer", 0.92),
        ])
        store.save_entries(MemoryType.CONSTRAINT, [
            _entry("c-1", MemoryType.CONSTRAINT, "never commit secrets to the repository", 0.90),
        ])
        ctx = store.build_context_injection()
        assert "[IDENTITY]" in ctx
        assert "[CONSTRAINT]" in ctx

    def test_confidence_and_sessions_shown_in_output(self):
        store = _store()
        e = _entry("id-1", MemoryType.IDENTITY, "user is a Java developer", 0.92,
                   promotion_level_since=7)
        store.save_entries(MemoryType.IDENTITY, [e])
        ctx = store.build_context_injection()
        assert "conf:0.92" in ctx
        assert "7s" in ctx, "Session count should appear in context injection"


# ════════════════════════════════════════════════════════════════════════════
# 4. Conflict tiebreaker by created_at
# ════════════════════════════════════════════════════════════════════════════

class TestConflictTiebreakerByDate:

    def test_small_gap_creates_petition_keeps_both_active(self):
        """
        When |gap| <= 0.10 the Neuralyzer escalates to a Council petition
        instead of auto-archiving. Both entries stay active until the user resolves.
        """
        store = _store()
        today = date.today()

        older = MemoryEntry(
            id="k-old", type=MemoryType.KNOWLEDGE,
            content="project uses MongoDB as primary database",
            confidence=0.82,
            created_at=today - timedelta(days=120),
            last_reinforced=today - timedelta(days=120),
        )
        newer = MemoryEntry(
            id="k-new", type=MemoryType.KNOWLEDGE,
            content="project uses PostgreSQL as primary database",
            confidence=0.80,  # gap = 0.02 <= 0.10 → petition
            created_at=today - timedelta(days=5),
            last_reinforced=today - timedelta(days=5),
        )
        older.conflicts_with = [ConflictRef(id=newer.id, content=newer.content, conflict_type="heuristic")]
        newer.conflicts_with = [ConflictRef(id=older.id, content=older.content, conflict_type="heuristic")]
        store.save_entries(MemoryType.KNOWLEDGE, [older, newer])

        Neuralyzer(store).run(dry_run=False)

        active_ids = {e.id for e in store.by_type(MemoryType.KNOWLEDGE)}
        assert "k-new" in active_ids, "Newer entry should still be active (awaiting petition)"
        assert "k-old" in active_ids, "Older entry should still be active (awaiting petition)"
        assert store.pending_petitions_count() == 1, "A petition should have been created"

    def test_large_gap_still_wins_by_confidence(self):
        """When gap > 0.10, higher confidence still wins regardless of date."""
        store = _store()
        today = date.today()

        older_high = MemoryEntry(
            id="k-old-h", type=MemoryType.KNOWLEDGE,
            content="frontend uses React",
            confidence=0.92,
            created_at=today - timedelta(days=200),
            last_reinforced=today - timedelta(days=200),
        )
        newer_low = MemoryEntry(
            id="k-new-l", type=MemoryType.KNOWLEDGE,
            content="frontend uses Angular",
            confidence=0.70,  # gap = 0.22 > 0.10, older_high wins
            created_at=today - timedelta(days=1),
            last_reinforced=today - timedelta(days=1),
        )
        older_high.conflicts_with = [ConflictRef(id=newer_low.id, content=newer_low.content, conflict_type="heuristic")]
        newer_low.conflicts_with = [ConflictRef(id=older_high.id, content=older_high.content, conflict_type="heuristic")]
        store.save_entries(MemoryType.KNOWLEDGE, [older_high, newer_low])

        Neuralyzer(store).run(dry_run=False)

        active_ids = {e.id for e in store.by_type(MemoryType.KNOWLEDGE)}
        assert "k-old-h" in active_ids, "High-confidence entry should win despite being older"
        assert "k-new-l" not in active_ids


# ════════════════════════════════════════════════════════════════════════════
# 5. mib_learn adaptive acceleration
# ════════════════════════════════════════════════════════════════════════════

class TestMibLearnAdaptiveAcceleration:

    def test_consecutive_signal_count_returns_1_for_fresh_signal(self):
        store = _store()
        learn = MibLearn(store, TriggerScorer(store))
        current = [{"signal": "lambda_all", "direction": "up", "reason": "test"}]
        counts = learn._consecutive_signal_count(current)
        assert counts.get("lambda_all", 1) == 1

    def test_consecutive_signal_count_accumulates_across_sessions(self):
        import yaml
        store = _store()
        learn = MibLearn(store, TriggerScorer(store))

        # Simulate 3 past sessions that all fired the same signal
        log_path = store.path / "telemetry" / "learn_log.yaml"
        past_log = [
            {"session": "2026-06-01", "adjustments": [{"signal": "lambda_all", "direction": "up"}]},
            {"session": "2026-06-02", "adjustments": [{"signal": "lambda_all", "direction": "up"}]},
            {"session": "2026-06-03", "adjustments": [{"signal": "lambda_all", "direction": "up"}]},
        ]
        log_path.write_text(yaml.dump(past_log), encoding="utf-8")

        current = [{"signal": "lambda_all", "direction": "up", "reason": "test"}]
        counts = learn._consecutive_signal_count(current)
        assert counts["lambda_all"] >= 4, \
            "Should count 3 past + 1 current = 4 consecutive"

    def test_accelerated_delta_applied_after_3_consecutive(self):
        import yaml
        store = _store()
        learn = MibLearn(store, TriggerScorer(store))

        # Seed 3 past sessions with stale signal
        log_path = store.path / "telemetry" / "learn_log.yaml"
        past = [
            {"session": f"2026-05-{10+i}", "adjustments": [{"signal": "lambda_all", "direction": "up"}]}
            for i in range(3)
        ]
        log_path.write_text(yaml.dump(past), encoding="utf-8")

        # Save initial decay rates
        initial_rates = {t.value: 0.050 for t in MemoryType
                         if t not in (MemoryType.IDENTITY, MemoryType.VALUE)}
        store.save_decay_rates(initial_rates)

        # Run learn with a stale signal
        transcript = "we already updated that, it's old"
        learn.run(session_transcript=transcript)

        rates_after = store.load_decay_rates()
        knowledge_rate = rates_after.get("knowledge", 0.050)
        # WEIGHT_DELTA_ACCEL * 0.5 = 0.04 applied to lambda (accelerated)
        expected_delta = WEIGHT_DELTA_ACCEL * 0.5
        assert knowledge_rate > 0.050, \
            "Decay rate should increase when stale pattern fires repeatedly"
        assert knowledge_rate >= 0.050 + expected_delta - 0.001, \
            f"Expected accelerated delta {expected_delta}, got {knowledge_rate - 0.050:.4f}"


# ════════════════════════════════════════════════════════════════════════════
# 6. Auto-reinforcement via LLM
# ════════════════════════════════════════════════════════════════════════════

class TestAutoReinforce:

    def test_auto_reinforce_updates_confidence_and_last_reinforced(self):
        base = Path(tempfile.mkdtemp())
        llm = _llm_returning(["k-ibm-mq"])  # LLM says this entry was referenced
        m = MIB(agent="test", base_dir=base, llm_client=llm)

        entry = _entry("k-ibm-mq", MemoryType.KNOWLEDGE,
                       "project uses IBM MQ for async messaging", 0.70, days_old=30)
        m.store.save_entries(MemoryType.KNOWLEDGE, [entry])

        conf_before = m.store.by_type(MemoryType.KNOWLEDGE)[0].confidence
        last_reinforced_before = m.store.by_type(MemoryType.KNOWLEDGE)[0].last_reinforced

        m._auto_reinforce("we should use IBM MQ correlationId for async patterns")

        e_after = m.store.by_type(MemoryType.KNOWLEDGE)[0]
        assert e_after.confidence > conf_before, \
            "Auto-reinforce must increase confidence"
        assert e_after.last_reinforced >= last_reinforced_before, \
            "last_reinforced must be updated"

    def test_auto_reinforce_is_noop_when_llm_returns_empty(self):
        base = Path(tempfile.mkdtemp())
        llm = _llm_returning([])  # LLM finds nothing relevant
        m = MIB(agent="test", base_dir=base, llm_client=llm)

        entry = _entry("k-1", MemoryType.KNOWLEDGE, "project uses Spring Boot", 0.75)
        m.store.save_entries(MemoryType.KNOWLEDGE, [entry])
        conf_before = m.store.by_type(MemoryType.KNOWLEDGE)[0].confidence

        m._auto_reinforce("unrelated conversation about cooking")

        assert m.store.by_type(MemoryType.KNOWLEDGE)[0].confidence == conf_before

    def test_auto_reinforce_called_during_session_end_when_llm_present(self):
        base = Path(tempfile.mkdtemp())
        llm = _llm_returning([])  # won't reinforce, just verifies the call is made
        m = MIB(agent="test", base_dir=base, llm_client=llm)

        with patch.object(m, "_auto_reinforce", wraps=m._auto_reinforce) as mock_ar:
            m.session_end(events=[], session_transcript="a non-empty transcript")
        mock_ar.assert_called_once()

    def test_auto_reinforce_not_called_without_llm(self):
        base = Path(tempfile.mkdtemp())
        m = MIB(agent="test", base_dir=base, llm_client=None)

        with patch.object(m, "_auto_reinforce", wraps=m._auto_reinforce) as mock_ar:
            m.session_end(events=[], session_transcript="some transcript")
        mock_ar.assert_not_called()


# ════════════════════════════════════════════════════════════════════════════
# 7. Semantic recall
# ════════════════════════════════════════════════════════════════════════════

class TestSemanticRecall:

    def _populate_archive(self, m: MIB) -> str:
        """Archive one entry and return its original_id."""
        entry = MemoryEntry(
            id="k-kafka", type=MemoryType.KNOWLEDGE,
            content="kafka is used for event streaming between microservices",
            confidence=0.35,  # below min → will be archived
            created_at=date.today() - timedelta(days=60),
            last_reinforced=date.today() - timedelta(days=60),
        )
        m.store.save_entries(MemoryType.KNOWLEDGE, [entry])
        Neuralyzer(m.store).run(dry_run=False)
        return "k-kafka"

    def test_semantic_recall_returns_llm_matched_entries(self):
        base = Path(tempfile.mkdtemp())
        original_id = None

        # First pass: populate archive without LLM
        m_setup = MIB(agent="test", base_dir=base, llm_client=None)
        original_id = self._populate_archive(m_setup)

        # Now test semantic recall with LLM that matches the archived entry
        llm = _llm_returning([original_id])
        m = MIB(agent="test", base_dir=base, llm_client=llm)

        recalled = m._semantic_recall("event streaming architecture")
        assert len(recalled) > 0, "LLM-matched archived entry should be recalled"
        assert any("kafka" in e.content.lower() for e in recalled)

    def test_semantic_recall_falls_back_to_keyword_if_keyword_hits(self):
        """If keyword recall finds results, LLM is not called."""
        base = Path(tempfile.mkdtemp())
        m_setup = MIB(agent="test", base_dir=base, llm_client=None)
        self._populate_archive(m_setup)

        llm = MagicMock()
        m = MIB(agent="test", base_dir=base, llm_client=llm)

        # "kafka" is a recall_trigger of the archived entry → keyword match
        m._semantic_recall("kafka")
        llm.messages.create.assert_not_called()

    def test_semantic_recall_returns_empty_when_archive_empty(self):
        base = Path(tempfile.mkdtemp())
        llm = _llm_returning([])
        m = MIB(agent="test", base_dir=base, llm_client=llm)
        assert m._semantic_recall("anything") == []
