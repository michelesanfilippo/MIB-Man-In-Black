"""
Tests for the event extraction pipeline.

Uses a mock LLM client so no real API calls are made.
Tests cover: turn parsing, noise filtering, signal building,
dedup behaviour in ingest_events, and privacy filter logic.
"""
import json
from datetime import date
from unittest.mock import MagicMock, patch
import pytest

from mib.core.models import Event, MemoryType, SignalType
from mib.extraction.extractor import (
    _split_turns,
    _is_extractable,
    _parse_json_array,
    extract_events,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_llm_response(payload) -> MagicMock:
    """Create a mock LLM message response wrapping payload as JSON."""
    mock_content = MagicMock()
    mock_content.text = json.dumps(payload)
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    return mock_response


def _make_llm(extract_payload, consolidate_payload=None, privacy_payload=None) -> MagicMock:
    """
    Mock LLM that returns different payloads per call order:
      call 1..N-2  → extract_payload (same response for every turn)
      call N-1     → consolidate_payload (or extract_payload if not given)
      call N       → privacy_payload (or auto-approve everything)
    """
    llm = MagicMock()
    call_count = [0]
    extract_resp = _make_llm_response(extract_payload)
    consolidate_resp = _make_llm_response(consolidate_payload or extract_payload)

    def _privacy_auto_approve(events_payload):
        # Mark everything safe
        approved = [dict(e, safe=True) for e in events_payload]
        return _make_llm_response(approved)

    def _side_effect(**kwargs):
        call_count[0] += 1
        msgs = kwargs.get("messages", [])
        content = msgs[0]["content"] if msgs else ""
        if "privacy filter" in content.lower():
            # Parse candidates from the prompt and auto-approve
            try:
                match = json.loads(content.split("CANDIDATES:\n")[1].split("\n\nRules")[0])
                return _privacy_auto_approve(match)
            except Exception:
                return _make_llm_response([])
        if "consolidation" in content.lower():
            return consolidate_resp
        return extract_resp

    llm.messages.create.side_effect = _side_effect
    return llm


# ── Unit: turn parsing ────────────────────────────────────────────────────────

def test_split_turns_structured():
    transcript = (
        "Human: I always use Spring Boot for backend projects.\n\n"
        "Assistant: Understood. Would you like me to set up a new Spring Boot app?"
    )
    turns = _split_turns(transcript)
    assert len(turns) == 2
    assert turns[0][0] == "user"
    assert "Spring Boot" in turns[0][1]
    assert turns[1][0] == "assistant"


def test_split_turns_user_variant():
    transcript = "User: We use IBM MQ for messaging.\n\nAssistant: Got it."
    turns = _split_turns(transcript)
    assert turns[0][0] == "user"
    assert turns[1][0] == "assistant"


def test_split_turns_strips_code_blocks():
    transcript = (
        "Human: Here is the code:\n```python\nprint('hello')\n```\nWe use Python 3.11."
    )
    turns = _split_turns(transcript)
    assert turns[0][0] == "user"
    assert "```" not in turns[0][1]
    assert "Python 3.11" in turns[0][1]


# ── Unit: extractability filter ───────────────────────────────────────────────

def test_extractable_normal_text():
    assert _is_extractable("We always use PostgreSQL for persistence in this project.") is True


def test_not_extractable_too_short():
    assert _is_extractable("ok") is False


def test_not_extractable_tool_output():
    assert _is_extractable("$ git status\nnothing to commit") is False


def test_not_extractable_mostly_code():
    text = "[CODE] " * 30
    assert _is_extractable(text) is False


# ── Unit: JSON array parser ───────────────────────────────────────────────────

def test_parse_json_array_clean():
    raw = '[{"a": 1}, {"b": 2}]'
    result = _parse_json_array(raw)
    assert result == [{"a": 1}, {"b": 2}]


def test_parse_json_array_with_fences():
    raw = "```json\n[{\"signal_type\": \"knowledge_signal\"}]\n```"
    result = _parse_json_array(raw)
    assert result[0]["signal_type"] == "knowledge_signal"


def test_parse_json_array_garbage():
    assert _parse_json_array("not json at all") == []


# ── Integration: extract_events ───────────────────────────────────────────────

_KNOWLEDGE_SIGNAL = [{
    "signal_type": "knowledge_signal",
    "candidate_type": "knowledge",
    "candidate_content": "project uses IBM MQ for async messaging",
    "confidence": 0.85,
    "raw_excerpt": "we use IBM MQ for async messaging",
}]


def test_extract_events_no_llm_returns_empty():
    events = extract_events("Human: hello\nAssistant: world", llm=None)
    assert events == []


def test_extract_events_empty_transcript_returns_empty():
    llm = _make_llm([])
    events = extract_events("", llm=llm)
    assert events == []


def test_extract_events_produces_event_objects():
    llm = _make_llm(_KNOWLEDGE_SIGNAL)
    transcript = (
        "Human: We use IBM MQ for async messaging between our microservices.\n\n"
        "Assistant: Understood, I will keep that in mind."
    )
    events = extract_events(transcript, session_id="s-test", llm=llm)
    assert len(events) >= 1
    ev = events[0]
    assert isinstance(ev, Event)
    assert ev.signal_type == SignalType.KNOWLEDGE_SIGNAL
    assert ev.candidate_type == MemoryType.KNOWLEDGE
    assert ev.privacy_cleared is True
    assert ev.session_id == "s-test"


def test_extract_events_low_confidence_excluded():
    low_conf = [{
        "signal_type": "preference_signal",
        "candidate_type": "preference",
        "candidate_content": "maybe user likes dark mode",
        "confidence": 0.30,  # below 0.50 threshold
        "raw_excerpt": "maybe",
    }]
    llm = _make_llm(low_conf)
    transcript = "Human: Maybe I like dark mode.\nAssistant: Ok."
    events = extract_events(transcript, llm=llm)
    # Should not produce events from low-confidence candidates
    assert all(ev.candidate_confidence >= 0.50 for ev in events)


def test_extract_events_assistant_cannot_have_preference_signal():
    pref = [{
        "signal_type": "preference_signal",
        "candidate_type": "preference",
        "candidate_content": "user prefers short methods",
        "confidence": 0.80,
        "raw_excerpt": "you seem to prefer short methods",
    }]
    llm = _make_llm(pref)
    # Only assistant turn in transcript
    transcript = "Assistant: You seem to prefer short methods based on your code."
    events = extract_events(transcript, llm=llm)
    # preference_signal from assistant turn must be dropped
    for ev in events:
        assert ev.signal_type != SignalType.PREFERENCE_SIGNAL


# ── Integration: ingest_events dedup ─────────────────────────────────────────

def test_ingest_events_dedup_exact():
    """Ingesting the same content twice should not create duplicate entries."""
    import tempfile
    from pathlib import Path
    from mib.memory.store import MemoryStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = MemoryStore(Path(tmpdir))
        today = date.today()

        event = Event(
            event_id="ev-0001",
            session_id="s-test",
            session_date=today,
            turn=1,
            speaker="user",
            raw_excerpt="we use IBM MQ",
            signal_type=SignalType.KNOWLEDGE_SIGNAL,
            candidate_type=MemoryType.KNOWLEDGE,
            candidate_content="project uses IBM MQ for async messaging",
            candidate_confidence=0.80,
            privacy_cleared=True,
        )

        store.ingest_events([event])
        store.ingest_events([event])  # second identical ingest

        entries = store.by_type(MemoryType.KNOWLEDGE)
        contents = [e.content for e in entries]
        assert contents.count("project uses IBM MQ for async messaging") == 1


def test_ingest_events_skips_privacy_not_cleared():
    import tempfile
    from pathlib import Path
    from mib.memory.store import MemoryStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = MemoryStore(Path(tmpdir))
        event = Event(
            event_id="ev-0002",
            session_id="s-test",
            session_date=date.today(),
            turn=1,
            speaker="user",
            raw_excerpt="my password is abc123",
            signal_type=SignalType.KNOWLEDGE_SIGNAL,
            candidate_type=MemoryType.KNOWLEDGE,
            candidate_content="password is abc123",
            candidate_confidence=0.90,
            privacy_cleared=False,  # not cleared!
        )
        store.ingest_events([event])
        assert store.by_type(MemoryType.KNOWLEDGE) == []


def test_ingest_events_respects_max_active():
    """Entries over MAX_ACTIVE cap are dropped (lowest confidence dropped first)."""
    import tempfile
    from pathlib import Path
    from mib.memory.store import MemoryStore
    from mib.core.models import MAX_ACTIVE

    cap = MAX_ACTIVE[MemoryType.KNOWLEDGE]

    with tempfile.TemporaryDirectory() as tmpdir:
        store = MemoryStore(Path(tmpdir))
        today = date.today()

        events = [
            Event(
                event_id=f"ev-{i:04d}",
                session_id="s-test",
                session_date=today,
                turn=i,
                speaker="user",
                raw_excerpt=f"fact {i}",
                signal_type=SignalType.KNOWLEDGE_SIGNAL,
                candidate_type=MemoryType.KNOWLEDGE,
                candidate_content=f"knowledge entry number {i}",
                candidate_confidence=0.55 + (i % 10) * 0.04,
                privacy_cleared=True,
            )
            for i in range(cap + 20)
        ]
        store.ingest_events(events)
        assert len(store.by_type(MemoryType.KNOWLEDGE)) <= cap
