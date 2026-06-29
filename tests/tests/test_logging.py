"""
Tests for mib.utils.redact and mib.utils.logging.
"""
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from mib.utils.redact import redact, has_sensitive
from mib.utils.logging import log_error, recent_error, clear_errors, _MAX_BYTES


# ── redact ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,label", [
    ("user@example.com",                                                 "email"),
    ("AKIAIOSFODNN7EXAMPLE",                                             "aws_key"),
    # anthropic_key requires >= 40 chars after the sk-ant- prefix to avoid
    # flagging unrelated short identifiers (see mib/utils/redact.py)
    ("sk-ant-api03-" + "a" * 45,                                         "anthropic_key"),
    # openai_key requires >= 40 chars after sk- to avoid catching things
    # like "sk-feature-xyz" branch names
    ("sk-" + "k" * 48,                                                   "openai_key"),
    ("IT60X0542811101000000123456",                                      "iban"),
    ("RSSMRA80A01H501U",                                                 "cf_it"),
    ("192.168.1.100",                                                    "private_ip"),
    ("10.0.0.1",                                                         "private_ip"),
    ("172.16.5.5",                                                       "private_ip"),
    # JWT (header.payload.sig)
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.sig123abc",               "jwt"),
])
def test_redact_positive(text, label):
    result = redact(text)
    assert f"[REDACTED:{label}]" in result
    assert text not in result


@pytest.mark.parametrize("text", [
    "project uses Java 21",
    "user prefers short methods",
    "kafka topic consumer-group",
    "Spring Boot 3.5",
    "https://api.example.com/public",
])
def test_redact_no_false_positive(text):
    assert redact(text) == text


def test_has_sensitive_returns_true():
    assert has_sensitive("my email is user@example.com") is True


def test_has_sensitive_returns_false():
    assert has_sensitive("project uses Java 21") is False


# ── log_error + rotation ──────────────────────────────────────────────────────

def test_log_error_writes_entry(tmp_path):
    log = tmp_path / "mib_error.log"
    with patch("mib.utils.logging._LOG_PATH", log):
        try:
            raise ValueError("test error")
        except ValueError as e:
            log_error("session-end", "user", e)

    assert log.exists()
    content = log.read_text()
    assert "hook:session-end" in content
    assert "agent:user" in content


def test_log_error_redacts_sensitive_content(tmp_path):
    log = tmp_path / "mib_error.log"

    class SensitiveError(Exception):
        pass

    with patch("mib.utils.logging._LOG_PATH", log):
        try:
            raise SensitiveError("key AKIAIOSFODNN7EXAMPLE leaked")
        except SensitiveError as e:
            log_error("session-end", "user", e)

    content = log.read_text()
    assert "AKIAIOSFODNN7EXAMPLE" not in content
    assert "[REDACTED:aws_key]" in content


def test_log_error_rotates_when_exceeds_limit(tmp_path):
    log = tmp_path / "mib_error.log"
    # Write just over the limit
    log.write_text("x" * (_MAX_BYTES + 1), encoding="utf-8")

    with patch("mib.utils.logging._LOG_PATH", log):
        try:
            raise RuntimeError("after rotation")
        except RuntimeError as e:
            log_error("hook", "user", e)

    rotated = log.with_suffix(".log.1")
    assert rotated.exists(), "original should have been rotated"
    assert log.exists(), "new log file should exist after rotation"
    # The new log should be smaller than the limit
    assert log.stat().st_size < _MAX_BYTES


def test_recent_error_true_when_file_just_written(tmp_path):
    log = tmp_path / "mib_error.log"
    log.write_text("error", encoding="utf-8")
    with patch("mib.utils.logging._LOG_PATH", log):
        assert recent_error(within_hours=1) is True


def test_recent_error_false_when_no_file(tmp_path):
    log = tmp_path / "nonexistent.log"
    with patch("mib.utils.logging._LOG_PATH", log):
        assert recent_error(within_hours=1) is False


def test_clear_errors_truncates_log(tmp_path):
    log = tmp_path / "mib_error.log"
    log.write_text("some old errors", encoding="utf-8")
    with patch("mib.utils.logging._LOG_PATH", log):
        clear_errors()
    assert log.read_text() == ""
