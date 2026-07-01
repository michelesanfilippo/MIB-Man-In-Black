"""
Tests for mib.commands.preview.format_neuralyze_preview.

The formatter is a pure function over a result dict — no Click, no Console —
so we exercise every branch with fixture dicts.
"""
from __future__ import annotations

from mib.commands.preview import format_neuralyze_preview


def test_empty_result_returns_default_message():
    assert format_neuralyze_preview({}) == "Nothing to do."


def test_archive_section_rendered():
    result = {
        "archive": [
            {"id": "k-1", "type": "knowledge", "content": "stale fact", "reason": "low_confidence"},
        ],
    }
    out = format_neuralyze_preview(result)
    assert "ARCHIVE  (1)" in out
    assert "k-1" in out
    assert "stale fact" in out
    assert "low_confidence" in out


def test_promote_uses_to_type_when_reason_missing():
    result = {
        "promote": [
            {"id": "k-9", "type": "knowledge", "content": "promoted", "to_type": "pattern"},
        ],
    }
    out = format_neuralyze_preview(result)
    assert "PROMOTE  (1)" in out
    assert "pattern" in out


def test_health_delta_positive_shows_plus_sign():
    result = {
        "health_before": 70, "health_after": 85, "health_delta": 15,
        "coherence_before": 60, "coherence_after": 75,
    }
    out = format_neuralyze_preview(result)
    assert "Health: 70 -> 85 (+15)" in out
    assert "Coherence: 60 -> 75" in out


def test_health_delta_negative_keeps_minus():
    result = {
        "health_before": 80, "health_after": 70, "health_delta": -10,
        "coherence_before": 75, "coherence_after": 75,
    }
    out = format_neuralyze_preview(result)
    assert "Health: 80 -> 70 (-10)" in out


def test_health_delta_zero_omits_delta_suffix():
    result = {
        "health_before": 80, "health_after": 80, "health_delta": 0,
        "coherence_before": 75, "coherence_after": 75,
    }
    out = format_neuralyze_preview(result)
    assert "Health: 80 -> 80  |" in out
    assert "(+0)" not in out
    assert "(-0)" not in out


def test_non_dict_entries_are_skipped():
    result = {
        "archive": ["not a dict", {"id": "k-1", "type": "knowledge", "content": "ok"}],
    }
    out = format_neuralyze_preview(result)
    assert "k-1" in out
    assert "not a dict" not in out


def test_all_four_action_keys_render_in_order():
    result = {
        "archive":     [{"id": "a", "type": "knowledge", "content": "x"}],
        "promote":     [{"id": "b", "type": "knowledge", "content": "y", "to_type": "pattern"}],
        "consolidate": [{"id": "c", "type": "pattern",   "content": "z"}],
        "protect":     [{"id": "d", "type": "identity",  "content": "w"}],
    }
    out = format_neuralyze_preview(result)
    pos = [out.find(k) for k in ("ARCHIVE", "PROMOTE", "CONSOLIDATE", "PROTECT")]
    assert all(p >= 0 for p in pos)
    assert pos == sorted(pos)
