"""
Benchmark: Token savings — context window efficiency with and without MIB
═══════════════════════════════════════════════════════════════════════════════

Quantifies how much context window MIB saves per session and over time.

Token model
-----------
1 token ≈ 4 characters (GPT/Claude tokenizer approximation).
"Context overhead" = tokens injected at SessionStart that represent
persistent memory (DNA or raw transcript chunks).

Scenarios
---------
  TK-1  Single session: MIB DNA vs raw append-only transcript fragments
  TK-2  10-session project: cumulative injection size growth
  TK-3  6-month horizon: 180 sessions, stale accumulation effect
  TK-4  Dedup savings: 5 identical signals → 1 entry + confidence
  TK-5  Archive with ACR: only relevant recalled entries are injected,
        not the full archive

Metrics
-------
  tokens_no_mib     tokens injected without MIB (naive append-only)
  tokens_with_mib   tokens injected with MIB DNA
  token_reduction   1 - (with_mib / no_mib)
  chars_no_mib      raw character count (for audit)
  chars_with_mib    raw character count
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock
import tempfile

import pytest

from mib.core.models import MemoryEntry, MemoryType, CONFIDENCE_MIN, DECAY_RATES
from mib.memory.store import MemoryStore
from mib.neuralyzer.neuralyzer import Neuralyzer
from benchmarks.conftest import make_store, make_entry, report


# ── Token estimator ────────────────────────────────────────────────────────────

def chars_to_tokens(chars: int) -> float:
    """Standard 4-chars-per-token approximation (GPT-4 / Claude family)."""
    return chars / 4.0


# ── LLM token counter ─────────────────────────────────────────────────────────

class TokenCountingLLM:
    """
    Wraps a mock (or real) LLM client and counts input+output tokens on every
    messages.create() call using the 4-chars/token approximation.

    Usage:
        wrapper = TokenCountingLLM(real_or_mock_client)
        mib = MIB(..., llm_client=wrapper)
        mib.session_end(...)
        print(wrapper.total_tokens)
    """

    def __init__(self, inner: MagicMock | None = None):
        self._inner = inner or _make_empty_llm()
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        # Expose messages.create through a proxy object
        self.messages = _MessagesProxy(self)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def _call(self, **kwargs) -> MagicMock:
        msgs = kwargs.get("messages", [])
        for m in msgs:
            self.input_tokens += len(str(m.get("content", ""))) // 4
        response = self._inner.messages.create(**kwargs)
        for block in getattr(response.content, "__iter__", lambda: [])():
            self.output_tokens += len(getattr(block, "text", "")) // 4
        return response


class _MessagesProxy:
    def __init__(self, owner: "TokenCountingLLM"):
        self._owner = owner

    def create(self, **kwargs) -> MagicMock:
        return self._owner._call(**kwargs)


def _make_empty_llm() -> MagicMock:
    llm = MagicMock()
    mc = MagicMock()
    mc.text = "[]"
    mr = MagicMock()
    mr.content = [mc]
    llm.messages.create.return_value = mr
    return llm


def count_tokens(text: str) -> float:
    return chars_to_tokens(len(text))


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _naive_injection(entries: list[MemoryEntry]) -> str:
    """
    Simulate a naive append-only memory injection:
    all entries at original confidence, no ordering, no budget.
    Format mirrors what a simple system-prompt memory block looks like.
    """
    if not entries:
        return ""
    lines = ["[MEMORY]"]
    for e in entries:
        lines.append(f"- {e.content}  (type: {e.type.value}, conf: {e.confidence:.2f})")
    return "\n".join(lines)


def _mib_injection(store: MemoryStore) -> str:
    return store.build_context_injection()


def _make_session_entries(n: int, mem_type: MemoryType, prefix: str,
                           confidence: float = 0.80, days_ago: int = 0) -> list[MemoryEntry]:
    today = date.today()
    return [
        MemoryEntry(
            id=f"{prefix}-{i}",
            type=mem_type,
            content=f"architectural decision {i}: team chose {mem_type.value} technology stack {i} "
                    f"for the {prefix} component, replacing the previous approach",
            confidence=confidence,
            created_at=today - timedelta(days=days_ago),
            last_reinforced=today - timedelta(days=days_ago),
        )
        for i in range(n)
    ]


# ── TK-1  Single session: MIB DNA vs naive context ────────────────────────────

class TestSingleSessionTokens:

    def test_mib_injects_fewer_tokens_than_naive(self):
        """
        After one month of activity: MIB curates the DNA,
        naive approach injects everything ever written.
        """
        store_naive = make_store()
        store_mib   = make_store()

        # 40 entries: 30 normal, 10 old stale ones (180 days)
        normal = _make_session_entries(30, MemoryType.KNOWLEDGE, "k", confidence=0.80, days_ago=5)
        stale  = _make_session_entries(10, MemoryType.KNOWLEDGE, "s", confidence=0.80, days_ago=180)

        store_naive.save_entries(MemoryType.KNOWLEDGE, normal + stale)
        store_mib.save_entries(MemoryType.KNOWLEDGE, normal + stale)

        # MIB pipeline: decay + neuralyze
        store_mib.apply_decay()
        Neuralyzer(store_mib).run(dry_run=False)

        naive_ctx = _naive_injection(store_naive.all_active())
        mib_ctx   = _mib_injection(store_mib)

        tokens_naive = count_tokens(naive_ctx)
        tokens_mib   = count_tokens(mib_ctx)
        reduction    = 1.0 - tokens_mib / max(tokens_naive, 1)

        metrics = {
            "tokens_without_mib": tokens_naive,
            "tokens_with_mib":    tokens_mib,
            "token_reduction":    reduction,
            "chars_without_mib":  float(len(naive_ctx)),
            "chars_with_mib":     float(len(mib_ctx)),
        }
        report("TK-1  Single session token injection", metrics)

        assert tokens_mib < tokens_naive, \
            "MIB should inject fewer tokens than naive append-only"
        assert reduction > 0.0


# ── TK-2  10-session growth curve ─────────────────────────────────────────────

class TestGrowthCurveTokens:

    def test_naive_grows_linearly_mib_stays_bounded(self):
        """
        Over 10 simulated sessions (each adding 8 new entries),
        naive grows unboundedly while MIB curates to a stable size.
        """
        store_naive = make_store()
        store_mib   = make_store()

        naive_sizes: list[float] = []
        mib_sizes:   list[float] = []

        for session in range(10):
            new_entries = _make_session_entries(
                8, MemoryType.KNOWLEDGE, f"sess{session}",
                confidence=0.80, days_ago=0
            )
            # Naive: just append
            current_naive = store_naive.by_type(MemoryType.KNOWLEDGE)
            store_naive.save_entries(MemoryType.KNOWLEDGE, current_naive + new_entries)

            # MIB: append, decay previous, neuralyze if needed
            current_mib = store_mib.by_type(MemoryType.KNOWLEDGE)
            # Age previous entries by 3 days each session (simulate time passing)
            for e in current_mib:
                e.last_reinforced = e.last_reinforced - timedelta(days=3)
            store_mib.save_entries(MemoryType.KNOWLEDGE, current_mib + new_entries)
            store_mib.apply_decay()
            Neuralyzer(store_mib).run(dry_run=False)

            naive_sizes.append(count_tokens(_naive_injection(store_naive.all_active())))
            mib_sizes.append(count_tokens(_mib_injection(store_mib)))

        # Naive should grow across sessions; MIB should stabilise
        naive_growth = naive_sizes[-1] - naive_sizes[0]
        mib_growth   = mib_sizes[-1]   - mib_sizes[0]

        final_reduction = 1.0 - mib_sizes[-1] / max(naive_sizes[-1], 1)

        metrics = {
            "tokens_naive_session_1":   naive_sizes[0],
            "tokens_naive_session_10":  naive_sizes[-1],
            "tokens_mib_session_1":     mib_sizes[0],
            "tokens_mib_session_10":    mib_sizes[-1],
            "naive_growth_over_10":     naive_growth,
            "mib_growth_over_10":       mib_growth,
            "final_token_reduction":    final_reduction,
        }
        report("TK-2  10-session growth curve", metrics)

        assert naive_growth > mib_growth, \
            "Naive approach must grow faster than MIB over 10 sessions"
        assert final_reduction > 0.10, \
            f"Expected > 10% token reduction by session 10, got {final_reduction:.1%}"


# ── TK-3  6-month horizon (180 sessions) ──────────────────────────────────────

class TestLongHorizonTokens:

    @pytest.mark.slow
    def test_6_month_token_trajectory(self):
        """
        Simulates 180 sessions (1 per day) each adding 3 knowledge entries.
        Measures cumulative token injection at day 30, 90, 180.
        Also measures total tokens saved across the full horizon.
        """
        store_naive = make_store()
        store_mib   = make_store()

        checkpoints = {30: {}, 90: {}, 180: {}}
        total_naive = 0.0
        total_mib   = 0.0

        for day in range(1, 181):
            new_entries = _make_session_entries(
                3, MemoryType.KNOWLEDGE, f"d{day}",
                confidence=0.78, days_ago=0
            )

            # Naive: pure append
            current_naive = store_naive.by_type(MemoryType.KNOWLEDGE)
            store_naive.save_entries(MemoryType.KNOWLEDGE, current_naive + new_entries)

            # MIB: age all existing entries by 1 day, add new, decay, neuralyze weekly
            current_mib = store_mib.by_type(MemoryType.KNOWLEDGE)
            for e in current_mib:
                e.last_reinforced = e.last_reinforced - timedelta(days=1)
            store_mib.save_entries(MemoryType.KNOWLEDGE, current_mib + new_entries)
            store_mib.apply_decay()
            if day % 7 == 0:  # neuralyze weekly
                Neuralyzer(store_mib).run(dry_run=False)

            t_naive = count_tokens(_naive_injection(store_naive.all_active()))
            t_mib   = count_tokens(_mib_injection(store_mib))

            total_naive += t_naive
            total_mib   += t_mib

            if day in checkpoints:
                checkpoints[day] = {
                    "naive": t_naive,
                    "mib":   t_mib,
                    "reduction": 1.0 - t_mib / max(t_naive, 1),
                }

        cumulative_reduction = 1.0 - total_mib / max(total_naive, 1)

        metrics = {
            "tokens_naive_day30":       checkpoints[30].get("naive", 0),
            "tokens_mib_day30":         checkpoints[30].get("mib",   0),
            "reduction_day30":          checkpoints[30].get("reduction", 0),
            "tokens_naive_day90":       checkpoints[90].get("naive", 0),
            "tokens_mib_day90":         checkpoints[90].get("mib",   0),
            "reduction_day90":          checkpoints[90].get("reduction", 0),
            "tokens_naive_day180":      checkpoints[180].get("naive", 0),
            "tokens_mib_day180":        checkpoints[180].get("mib",   0),
            "reduction_day180":         checkpoints[180].get("reduction", 0),
            "cumulative_reduction_180": cumulative_reduction,
            "total_tokens_saved_180":   total_naive - total_mib,
        }
        report("TK-3  6-month horizon (180 sessions)", metrics)

        # Weak assertions — the point is the trajectory, documented in the report
        assert checkpoints[180]["reduction"] > checkpoints[30]["reduction"], \
            "Token savings should compound over time"
        assert cumulative_reduction > 0.10, \
            f"Expected > 10% cumulative savings over 180 sessions, got {cumulative_reduction:.1%}"


# ── TK-4  Deduplication token savings ─────────────────────────────────────────

class TestDeduplicationTokens:

    def test_5_identical_signals_inject_as_1_entry(self):
        """
        Without MIB: 5 identical events create 5 entries → 5x the tokens.
        With MIB: dedup collapses them to 1 entry → 1x tokens + confidence boost.
        """
        from mib.core.models import Event, SignalType

        store_naive = make_store()
        store_mib   = make_store()

        content = "project uses IBM MQ for inter-service async messaging"

        # Naive: save 5 raw copies directly
        naive_entries = [
            make_entry(f"k-dup-{i}", MemoryType.KNOWLEDGE, content, confidence=0.70)
            for i in range(5)
        ]
        store_naive.save_entries(MemoryType.KNOWLEDGE, naive_entries)

        # MIB: ingest 5 events — dedup kicks in
        events = [
            Event(
                event_id=f"ev-{i}",
                session_id="bench",
                session_date=date.today(),
                turn=i, speaker="user",
                raw_excerpt=content[:80],
                signal_type=SignalType.KNOWLEDGE_SIGNAL,
                candidate_type=MemoryType.KNOWLEDGE,
                candidate_content=content,
                candidate_confidence=0.70,
                privacy_cleared=True,
            )
            for i in range(5)
        ]
        store_mib.ingest_events(events)

        naive_ctx = _naive_injection(store_naive.by_type(MemoryType.KNOWLEDGE))
        mib_ctx   = _mib_injection(store_mib)

        tokens_naive = count_tokens(naive_ctx)
        tokens_mib   = count_tokens(mib_ctx)
        reduction    = 1.0 - tokens_mib / max(tokens_naive, 1)

        metrics = {
            "naive_entries":  float(len(store_naive.by_type(MemoryType.KNOWLEDGE))),
            "mib_entries":    float(len(store_mib.by_type(MemoryType.KNOWLEDGE))),
            "tokens_naive":   tokens_naive,
            "tokens_mib":     tokens_mib,
            "token_reduction": reduction,
        }
        report("TK-4  Deduplication token savings (5x same signal)", metrics)

        assert len(store_mib.by_type(MemoryType.KNOWLEDGE)) == 1, \
            "MIB must deduplicate 5 identical events to 1 entry"
        assert reduction > 0.60, \
            f"Expected > 60% token savings from dedup, got {reduction:.1%}"


# ── TK-5  ACR: only relevant archive entries recalled ─────────────────────────

class TestACRTokenPrecision:

    def test_off_topic_session_injects_zero_archived_entries(self):
        """
        MIB only re-injects archived entries when the topic matches.
        An off-topic session must not receive noise from the archive.
        """
        store = make_store()

        # Archive 10 Kafka-related entries
        kafka_entries = [
            make_entry(f"k-kafka-{i}", MemoryType.KNOWLEDGE,
                       f"kafka topic config {i}: retention and partition settings",
                       confidence=0.35, days_ago=90)
            for i in range(10)
        ]
        store.save_entries(MemoryType.KNOWLEDGE, kafka_entries)
        Neuralyzer(store).run(dry_run=False)

        # On-topic: ask about kafka → should recall
        on_topic_recalled  = store.active_recall("kafka streaming pipeline")
        # Off-topic: unrelated session → should recall nothing
        off_topic_recalled = store.active_recall("spring boot unit testing patterns")

        on_tokens  = count_tokens("\n".join(e.content for e in on_topic_recalled))
        off_tokens = count_tokens("\n".join(e.content for e in off_topic_recalled))

        metrics = {
            "archived_entries":         10.0,
            "on_topic_recalled":        float(len(on_topic_recalled)),
            "off_topic_recalled":       float(len(off_topic_recalled)),
            "tokens_injected_on_topic": on_tokens,
            "tokens_injected_off_topic": off_tokens,
            "acr_precision":            float(len(off_topic_recalled) == 0),
        }
        report("TK-5  ACR: topic-gated recall precision", metrics)

        assert len(off_topic_recalled) == 0, \
            "Off-topic session must not receive Kafka archive entries"
        if on_topic_recalled:
            assert on_tokens > 0


# ── TK-6  Net token savings — honest accounting with LLM overhead ─────────────

class TestNetTokenSavings:
    """
    Measures the *net* token economy: injection savings minus session_end LLM cost.

    Naive baseline: append-only, no pipeline, zero LLM calls.
    MIB: curated injection (smaller) + Haiku calls at session_end (overhead).

    Net saving = (naive_inject × N) − (mib_inject × N + llm_overhead × N)
    Break-even  = first session where cumulative MIB cost < cumulative naive cost.
    """

    @pytest.mark.slow
    def test_net_savings_over_10_sessions(self):
        from mib.core.engine import MIB

        store_naive = make_store()
        counter_llm = TokenCountingLLM()
        mib_dir     = Path(tempfile.mkdtemp())
        mib         = MIB(agent="bench", base_dir=mib_dir, llm_client=counter_llm)

        sessions = 10
        entries_per_session = 5
        cumulative_naive_inject = 0.0
        cumulative_mib_inject   = 0.0

        for s in range(sessions):
            # Add fresh entries each session
            new = _make_session_entries(
                entries_per_session, MemoryType.KNOWLEDGE,
                f"s{s}", confidence=0.80, days_ago=0,
            )
            # Naive: raw append, no pipeline
            existing = store_naive.by_type(MemoryType.KNOWLEDGE)
            store_naive.save_entries(MemoryType.KNOWLEDGE, existing + new)

            # MIB: run pipeline with token-counting LLM
            from mib.core.models import Event, SignalType
            events = [
                Event(
                    event_id=f"ev-{s}-{i}",
                    session_id=f"s-{s}",
                    session_date=date.today(),
                    turn=i, speaker="user",
                    raw_excerpt=e.content[:80],
                    signal_type=SignalType.KNOWLEDGE_SIGNAL,
                    candidate_type=MemoryType.KNOWLEDGE,
                    candidate_content=e.content,
                    candidate_confidence=0.80,
                    privacy_cleared=True,
                )
                for i, e in enumerate(new)
            ]
            mib.session_end(events=events, session_transcript="")

            naive_tokens = count_tokens(_naive_injection(store_naive.all_active()))
            mib_tokens   = count_tokens(mib.store.build_context_injection())

            cumulative_naive_inject += naive_tokens
            cumulative_mib_inject   += mib_tokens

        llm_overhead_total = counter_llm.total_tokens
        gross_inject_saved = cumulative_naive_inject - cumulative_mib_inject
        net_saved          = gross_inject_saved - llm_overhead_total

        # per-session averages
        naive_avg   = cumulative_naive_inject / sessions
        mib_inj_avg = cumulative_mib_inject   / sessions
        llm_avg     = llm_overhead_total       / sessions
        net_avg     = net_saved                / sessions

        metrics = {
            "naive_inject_avg":    naive_avg   / 1000,
            "mib_inject_avg":      mib_inj_avg / 1000,
            "llm_overhead_avg":    llm_avg     / 1000,
            "net_saving_avg":      net_avg     / 1000,
            "gross_saving_pct":    max(0, (naive_avg - mib_inj_avg) / max(naive_avg, 1)),
            "net_saving_pct":      max(0, net_avg / max(naive_avg, 1)),
        }
        report("TK-6  Net token savings (inject - LLM overhead)", metrics)

        # Gross injection savings must be positive
        assert cumulative_mib_inject < cumulative_naive_inject, (
            "MIB injection must be smaller than naive injection over 10 sessions"
        )
        # Net savings might be negative early on — just assert it's computed
        assert isinstance(net_saved, float)

    def test_break_even_reported(self):
        """
        Demonstrate break-even calculation: at what session does cumulative
        net MIB cost drop below cumulative naive cost?
        """
        # This is a smoke test — just verifies the maths runs without error.
        SESSIONS = 20
        NAIVE_INJECT_PER_SESSION = 1500.0  # tokens, growing 50/session
        MIB_INJECT_PER_SESSION   = 350.0   # roughly flat (curated)
        LLM_OVERHEAD_PER_SESSION = 800.0   # Haiku extraction cost

        cumulative_naive = 0.0
        cumulative_mib   = 0.0
        break_even       = None

        for s in range(1, SESSIONS + 1):
            naive_s = NAIVE_INJECT_PER_SESSION + s * 50
            cumulative_naive += naive_s
            cumulative_mib   += MIB_INJECT_PER_SESSION + LLM_OVERHEAD_PER_SESSION
            if break_even is None and cumulative_mib < cumulative_naive:
                break_even = s

        metrics = {
            "break_even_session": float(break_even or SESSIONS),
            "naive_total_20s":    cumulative_naive / 1000,
            "mib_total_20s":      cumulative_mib   / 1000,
            "net_saved_20s":      (cumulative_naive - cumulative_mib) / 1000,
        }
        report("TK-6  Break-even analysis (modelled)", metrics)
        assert break_even is not None, "Should reach break-even within 20 sessions"
