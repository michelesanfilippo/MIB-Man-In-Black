"""
End-to-end pipeline tests.

Simulates full MIB sessions without real LLM calls:
  extract → ingest → decay → conflict_sweep → trigger → neuralyze → health

Goals:
  1. Verify the happy path produces a valid HealthReport
  2. Expose serialisation, state-reset, and counter bugs that only surface
     when multiple subsystems interact
  3. Confirm the Neuralyzer archives, promotes, and protects correctly
"""
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mib.core.engine import MIB
from mib.core.models import (
    ArchiveReason, ConflictRef, Event, HealthReport,
    MemoryEntry, MemoryType, SignalType,
)
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from mib.trigger.scorer import TriggerScorer


# ── Fixtures ──────────────────────────────────────────────────────────────────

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


def _event(
    eid: str,
    mem_type: MemoryType,
    content: str,
    signal: SignalType = SignalType.KNOWLEDGE_SIGNAL,
    confidence: float = 0.75,
) -> Event:
    return Event(
        event_id=eid,
        session_id="s-e2e",
        session_date=date.today(),
        turn=1,
        speaker="user",
        raw_excerpt=content[:80],
        signal_type=signal,
        candidate_type=mem_type,
        candidate_content=content,
        candidate_confidence=confidence,
        privacy_cleared=True,
    )


def _null_llm() -> MagicMock:
    """LLM mock that returns empty for everything — so no inference runs."""
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = "[]"
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    return llm


# ── Scenario A: basic ingest → health pipeline ────────────────────────────────

class TestBasicPipeline:

    def test_ingest_creates_entries(self):
        store = _store()
        events = [
            _event("ev-001", MemoryType.KNOWLEDGE, "project uses IBM MQ for messaging"),
            _event("ev-002", MemoryType.PREFERENCE, "user prefers short methods", SignalType.PREFERENCE_SIGNAL),
            _event("ev-003", MemoryType.CONSTRAINT, "never push directly to main branch", SignalType.CONSTRAINT_SIGNAL),
            _event("ev-004", MemoryType.GOAL, "deliver microservice refactor by end of sprint", SignalType.GOAL_SIGNAL),
            _event("ev-005", MemoryType.FACT, "Java 17 is the project JDK version"),
        ]
        store.ingest_events(events)

        assert len(store.by_type(MemoryType.KNOWLEDGE)) == 1
        assert len(store.by_type(MemoryType.PREFERENCE)) == 1
        assert len(store.by_type(MemoryType.CONSTRAINT)) == 1
        assert len(store.by_type(MemoryType.GOAL)) == 1
        assert len(store.by_type(MemoryType.FACT)) == 1

    def test_health_report_after_ingest(self):
        store = _store()
        for i in range(10):
            store.save_entries(
                MemoryType.KNOWLEDGE,
                store.by_type(MemoryType.KNOWLEDGE) + [
                    _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"knowledge entry {i}")
                ]
            )
        from mib.health.scorer import HealthScorer
        report = HealthScorer(store).compute()

        assert isinstance(report, HealthReport)
        assert 0 <= report.health_score <= 100
        assert 0 <= report.coherence_score <= 100
        assert report.total_active == 10

    def test_decay_reduces_confidence(self):
        store = _store()
        # Entry last reinforced 30 days ago → decay should reduce confidence
        old_entry = _entry("k-old", MemoryType.KNOWLEDGE, "old knowledge", confidence=0.90, days_old=30)
        store.save_entries(MemoryType.KNOWLEDGE, [old_entry])

        store.apply_decay()

        reloaded = store.by_type(MemoryType.KNOWLEDGE)
        assert reloaded[0].confidence < 0.90

    def test_decay_does_not_affect_identity(self):
        store = _store()
        old_id = _entry("id-old", MemoryType.IDENTITY, "senior Java developer", confidence=0.95, days_old=60)
        store.save_entries(MemoryType.IDENTITY, [old_id])

        store.apply_decay()

        reloaded = store.by_type(MemoryType.IDENTITY)
        assert reloaded[0].confidence == 0.95  # λ=0.000, no decay

    def test_trigger_score_returns_valid_object(self):
        store = _store()
        for i in range(5):
            store.save_entries(
                MemoryType.KNOWLEDGE,
                store.by_type(MemoryType.KNOWLEDGE) + [
                    _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"entry {i}", confidence=0.45)  # below min
                ]
            )
        scorer = TriggerScorer(store)
        score = scorer.compute()

        assert 0.0 <= score.total <= 1.0
        assert isinstance(score.should_fire, bool)
        assert score.low_confidence_ratio > 0  # all below min


# ── Scenario B: Neuralyzer full run ───────────────────────────────────────────

class TestNeuralyzer:

    def _store_with_low_conf_entries(self) -> MemoryStore:
        store = _store()
        entries = [
            _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"knowledge {i}", confidence=0.40, days_old=10)
            for i in range(5)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)
        return store

    def test_neuralyzer_dry_run_returns_plan_without_archiving(self):
        store = self._store_with_low_conf_entries()
        n = Neuralyzer(store)

        result = n.run(dry_run=True)

        assert isinstance(result, dict)
        assert "archive" in result
        assert "promote" in result
        assert result["dry_run"] is True
        # Entries should still be active after dry run
        assert len(store.by_type(MemoryType.KNOWLEDGE)) == 5

    def test_neuralyzer_live_archives_low_conf(self):
        store = self._store_with_low_conf_entries()
        n = Neuralyzer(store)

        result = n.run(dry_run=False)

        # All 5 entries are below CONFIDENCE_MIN[KNOWLEDGE]=0.50 → archived
        assert len(store.by_type(MemoryType.KNOWLEDGE)) == 0
        assert store.archive_count() == 5
        assert len(result["archive"]) == 5

    def test_neuralyzer_save_session_diff_does_not_crash(self):
        """
        BUG: neuralyzer passes raw plan (with MemoryEntry objects) to
        save_session_diff which calls yaml.dump. Pydantic v2 objects are
        not natively yaml-serializable.
        """
        store = self._store_with_low_conf_entries()
        n = Neuralyzer(store)
        # This should NOT raise a serialisation error
        n.run(dry_run=False)

        # Verify the diff was actually persisted
        diff = store.session_diff()
        assert isinstance(diff, dict)

    def test_neuralyzer_promotes_eligible_entry(self):
        store = _store()
        # knowledge entry eligible for promotion to pattern
        entry = _entry(
            "k-promo", MemoryType.KNOWLEDGE, "user always reviews PRs before merge",
            confidence=0.85, promotion_level_since=5
        )
        entry.promotion_level_since = 5  # >= min_sessions=4
        store.save_entries(MemoryType.KNOWLEDGE, [entry])

        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        assert len(result["promote"]) == 1
        assert result["promote"][0]["to_type"] == "pattern"
        assert len(store.by_type(MemoryType.PATTERN)) == 1
        assert len(store.by_type(MemoryType.KNOWLEDGE)) == 0

    def test_neuralyzer_shadow_hold_marks_not_archives(self):
        """
        shadow_hold is now randomised (~10% rate, seeded by session count).
        With 100 low-confidence entries we expect at least 1 to be held back.
        We verify that shadow_hold entries remain active while the rest are archived.
        """
        store = _store()
        entries = [
            _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"entry {i}", confidence=0.40)
            for i in range(100)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, entries)

        n = Neuralyzer(store)
        n.run(dry_run=False)

        active = store.by_type(MemoryType.KNOWLEDGE)
        archived_count = store.archive_count()

        # Every active entry must have shadow_hold=True
        for e in active:
            assert e.shadow_hold is True, f"Active entry {e.id} must have shadow_hold=True"

        # Total = active (shadow) + archived
        assert len(active) + archived_count == 100
        # At least 1 shadow_hold at 10% rate over 100 entries (statistically guaranteed)
        assert len(active) >= 1


# ── Scenario C: full session via MIB engine ───────────────────────────────────

class TestEngineEndToEnd:

    def _mib(self) -> tuple[MIB, Path]:
        tmpdir = Path(tempfile.mkdtemp())
        mib = MIB(agent="test-agent", base_dir=tmpdir, llm_client=_null_llm())
        return mib, tmpdir

    def test_session_start_returns_string(self):
        mib, _ = self._mib()
        ctx = mib.session_start()
        assert isinstance(ctx, str)
        assert "<MIB_DNA>" in ctx

    def test_session_end_with_events_returns_health_report(self):
        mib, _ = self._mib()
        events = [
            _event("ev-001", MemoryType.KNOWLEDGE, "team uses Kafka for events"),
            _event("ev-002", MemoryType.PREFERENCE, "user prefers functional style", SignalType.PREFERENCE_SIGNAL),
        ]
        report = mib.session_end(events=events)

        assert isinstance(report, HealthReport)
        assert report.total_active >= 2

    def test_session_end_with_no_events_no_transcript(self):
        """Empty session: no events, no transcript → pipeline runs without errors."""
        mib, _ = self._mib()
        report = mib.session_end(events=[])
        assert isinstance(report, HealthReport)

    def test_stop_buffers_reinforcement(self):
        mib, _ = self._mib()
        events = [_event("ev-001", MemoryType.KNOWLEDGE, "IBM MQ is the message broker")]
        mib.session_end(events=events)

        entries = mib.store.by_type(MemoryType.KNOWLEDGE)
        assert entries
        entry_id = entries[0].id
        original_conf = entries[0].confidence

        mib.stop([entry_id])
        mib.stop([entry_id])  # referenced twice → +0.06

        assert mib._reinforcement_buffer.get(entry_id, 0.0) == pytest.approx(0.06)

        # Flush via session_end
        mib.session_end(events=[])
        reloaded = mib.store.by_type(MemoryType.KNOWLEDGE)
        assert reloaded[0].confidence > original_conf
        assert mib._reinforcement_buffer == {}  # cleared after flush

    def test_multi_session_decay_and_trigger(self):
        """
        Simulate 4 sessions worth of decay on entries created with low confidence.
        After enough degradation, the trigger score should be non-trivial.
        """
        mib, _ = self._mib()

        # Seed with entries that are just above min confidence
        entries = [
            _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"knowledge {i}", confidence=0.55, days_old=0)
            for i in range(20)
        ]
        mib.store.save_entries(MemoryType.KNOWLEDGE, entries)

        # Simulate 4 sessions: apply decay as if 20 days elapsed between each
        for session in range(4):
            # Manually age entries by 20 days between sessions
            current = mib.store.by_type(MemoryType.KNOWLEDGE)
            aged = []
            for e in current:
                e.last_reinforced = e.last_reinforced - timedelta(days=20)
                aged.append(e)
            mib.store.save_entries(MemoryType.KNOWLEDGE, aged)
            mib.session_end(events=[])

        score = mib.store.compute_health()
        # After significant decay, health should have degraded
        assert score < 100

    def test_genome_returns_string(self):
        mib, _ = self._mib()
        events = [_event("ev-001", MemoryType.KNOWLEDGE, "Spring Boot 3 is the backend framework")]
        mib.session_end(events=events)

        genome = mib.genome()
        assert isinstance(genome, str)
        assert "KNOWLEDGE" in genome

    def test_why_returns_provenance(self):
        mib, _ = self._mib()
        events = [_event("ev-001", MemoryType.KNOWLEDGE, "project uses Oracle DB")]
        mib.session_end(events=events)

        entries = mib.store.by_type(MemoryType.KNOWLEDGE)
        assert entries
        why = mib.why(entries[0].id)

        assert isinstance(why, dict)
        assert "content" in why

    def test_diff_after_session(self):
        mib, _ = self._mib()
        # Populate store then trigger a neuralyzer run via low-confidence entries
        low_conf = [
            _entry(f"k-{i}", MemoryType.KNOWLEDGE, f"stale entry {i}", confidence=0.40)
            for i in range(3)
        ]
        mib.store.save_entries(MemoryType.KNOWLEDGE, low_conf)
        mib.neuralyze(dry_run=False)

        diff = mib.diff()
        assert isinstance(diff, dict)


# ── Scenario D: neuralyzation counter reset ───────────────────────────────────

class TestNeuralyzationCounterReset:

    def test_sessions_since_neuralyzation_resets_after_run(self):
        """
        BUG: After a Neuralyzation runs, sessions_since_last_neuralyzation
        should reset to 0. If the neuralyzer never writes a marker to the
        learn log, the counter stays at 99 forever.
        """
        store = _store()
        # Write 10 sessions to the learn log
        for i in range(10):
            store.append_learn_log([{"signal": "test", "direction": "up", "reason": "test"}])

        before = store.sessions_since_last_neuralyzation()

        # Run the neuralyzer
        n = Neuralyzer(store)
        n.run(dry_run=False)

        after = store.sessions_since_last_neuralyzation()
        # After a neuralyzation the counter should be much lower than before
        assert after < before

    def test_trigger_age_signal_resets_after_neuralyzation(self):
        """
        The age_since_last_neuralyzation signal contributes 0.10 to the
        trigger score. If it never resets, it permanently adds +0.10 bias.
        """
        store = _store()
        for i in range(10):
            store.append_learn_log([{"signal": "test", "direction": "up", "reason": "test"}])

        # Seed some entries so the scorer has something to work with
        entries = [_entry(f"k-{i}", MemoryType.KNOWLEDGE, f"entry {i}") for i in range(5)]
        store.save_entries(MemoryType.KNOWLEDGE, entries)

        n = Neuralyzer(store)
        n.run(dry_run=False)

        score = TriggerScorer(store).compute()
        # After neuralyzation, age signal should be near 0, not near 1
        assert score.age_since_last_neuralyzation < 0.5


# ── Scenario E: session_counts growth velocity ────────────────────────────────

class TestGrowthVelocity:

    def test_growth_velocity_tracked_across_sessions(self):
        """
        BUG: session_counts.yaml is never written, so growth_velocity()
        always returns 0.0. The engine should write the active count after
        each session_end.
        """
        tmpdir = Path(tempfile.mkdtemp())
        mib = MIB(agent="test-agent", base_dir=tmpdir, llm_client=_null_llm())

        # Session 1: 5 events
        mib.session_end(events=[
            _event(f"ev-{i}", MemoryType.KNOWLEDGE, f"knowledge {i}")
            for i in range(5)
        ])

        # Session 2: 5 more events (different content)
        mib.session_end(events=[
            _event(f"ev-{i+10}", MemoryType.KNOWLEDGE, f"more knowledge {i}")
            for i in range(5)
        ])

        session_counts_path = tmpdir / "agents" / "test-agent" / "telemetry" / "session_counts.yaml"
        assert session_counts_path.exists(), "session_counts.yaml should be written by engine"

        counts = yaml.safe_load(session_counts_path.read_text()) or []
        assert len(counts) >= 2
        assert all(isinstance(c, int) for c in counts)

    def test_growth_velocity_non_zero_after_growth(self):
        """After adding entries across sessions, growth_velocity should be > 0."""
        tmpdir = Path(tempfile.mkdtemp())
        mib = MIB(agent="test-agent", base_dir=tmpdir, llm_client=_null_llm())

        for session in range(3):
            mib.session_end(events=[
                _event(f"ev-{session*5+i}", MemoryType.KNOWLEDGE, f"entry session{session} item{i}")
                for i in range(5)
            ])

        velocity = mib.store.growth_velocity()
        assert velocity > 0.0


# ── Scenario F: conflict → health coherence impact ───────────────────────────

class TestConflictCoherence:

    def test_conflict_sweep_lowers_coherence(self):
        store = _store()
        # Two conflicting high-confidence entries
        a = _entry("k1", MemoryType.KNOWLEDGE, "frontend uses React", confidence=0.90)
        b = _entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular", confidence=0.88)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])

        from mib.health.scorer import HealthScorer
        before = HealthScorer(store).compute().coherence_score

        store.conflict_sweep()

        after = HealthScorer(store).compute().coherence_score
        assert after < before, "Coherence should drop when high-conf entries conflict"

    def test_neuralyzer_resolves_conflict_loser(self):
        store = _store()
        # a has higher confidence → b is the loser
        a = _entry("k1", MemoryType.KNOWLEDGE, "frontend uses React", confidence=0.90)
        b = _entry("k2", MemoryType.KNOWLEDGE, "frontend uses Angular", confidence=0.70)
        store.save_entries(MemoryType.KNOWLEDGE, [a, b])
        store.conflict_sweep()

        n = Neuralyzer(store)
        result = n.run(dry_run=False)

        archived_ids = [r["id"] for r in result["archive"]]
        assert "k2" in archived_ids
        assert "k1" not in archived_ids
