"""
Tests for mib.hooks.claude_code — hook payload parsing and output helpers.
"""
from __future__ import annotations
import io
import json
from unittest.mock import patch

from mib.hooks.claude_code import (
    read_hook_payload,
    emit_session_start_output,
    emit_status_line,
    extract_topic_from_payload,
)


# ── read_hook_payload ─────────────────────────────────────────────────────────

def test_read_hook_payload_valid_json():
    payload = {"transcript_path": "/tmp/t.jsonl", "agent": "user"}
    fake_stdin = io.StringIO(json.dumps(payload))
    with patch("mib.hooks.claude_code.sys.stdin", fake_stdin):
        fake_stdin.isatty = lambda: False
        result = read_hook_payload()
    assert result == payload


def test_read_hook_payload_empty_stdin():
    fake_stdin = io.StringIO("")
    with patch("mib.hooks.claude_code.sys.stdin", fake_stdin):
        fake_stdin.isatty = lambda: False
        result = read_hook_payload()
    assert result == {}


def test_read_hook_payload_whitespace_only():
    fake_stdin = io.StringIO("   \n  ")
    with patch("mib.hooks.claude_code.sys.stdin", fake_stdin):
        fake_stdin.isatty = lambda: False
        result = read_hook_payload()
    assert result == {}


def test_read_hook_payload_invalid_json():
    fake_stdin = io.StringIO("{not valid json}")
    with patch("mib.hooks.claude_code.sys.stdin", fake_stdin):
        fake_stdin.isatty = lambda: False
        result = read_hook_payload()
    assert result == {}


def test_read_hook_payload_tty_returns_empty(capsys):
    fake_stdin = io.StringIO('{"key": "val"}')
    fake_stdin.isatty = lambda: True
    with patch("mib.hooks.claude_code.sys.stdin", fake_stdin):
        result = read_hook_payload()
    assert result == {}


# ── emit_session_start_output ─────────────────────────────────────────────────

def test_emit_session_start_output_format(capsys):
    emit_session_start_output("DNA context here")
    captured = capsys.readouterr()
    data = json.loads(captured.out.strip())
    assert data["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert data["hookSpecificOutput"]["additionalContext"] == "DNA context here"


def test_emit_session_start_output_empty_context(capsys):
    emit_session_start_output("")
    captured = capsys.readouterr()
    data = json.loads(captured.out.strip())
    assert data["hookSpecificOutput"]["additionalContext"] == ""


# ── emit_status_line ──────────────────────────────────────────────────────────

def test_emit_status_line_format(capsys):
    emit_status_line(84, 91)
    captured = capsys.readouterr()
    assert "MIB  H:84  C:91" in captured.err


def test_emit_status_line_zero_values(capsys):
    emit_status_line(0, 0)
    captured = capsys.readouterr()
    assert "MIB  H:0  C:0" in captured.err


def test_emit_status_line_max_values(capsys):
    emit_status_line(100, 100)
    captured = capsys.readouterr()
    assert "MIB  H:100  C:100" in captured.err


# ── extract_topic_from_payload ────────────────────────────────────────────────

def test_extract_topic_from_workspace():
    payload = {"workspace": {"current_dir": "/home/user/my-project"}}
    assert extract_topic_from_payload(payload) == "/home/user/my-project"


def test_extract_topic_from_context():
    payload = {"context": {"topic": "Spring Boot migration"}}
    assert extract_topic_from_payload(payload) == "Spring Boot migration"


def test_extract_topic_workspace_takes_priority():
    payload = {
        "workspace": {"current_dir": "/home/user/project"},
        "context": {"topic": "other topic"},
    }
    assert extract_topic_from_payload(payload) == "/home/user/project"


def test_extract_topic_empty_payload():
    assert extract_topic_from_payload({}) is None


def test_extract_topic_missing_keys():
    assert extract_topic_from_payload({"agent": "user"}) is None
