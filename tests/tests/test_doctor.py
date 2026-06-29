"""
Tests for mib.doctor.checks — each check has at least one PASS + one FAIL/WARN scenario.
"""
from __future__ import annotations
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from mib.core.models import MemoryEntry, MemoryType
from mib.doctor.checks import (
    check_hooks_installed,
    check_model_reachable,
    check_yaml_integrity,
    check_archive_size,
    check_neuralyzation_age,
    check_identity_axes_orphan,
    check_recent_errors,
    run_all,
)
from tests.conftest import make_entry


# ── check_hooks_installed ─────────────────────────────────────────────────────

def test_hooks_installed_pass(tmp_path):
    settings = {
        "hooks": {
            "SessionStart": [{"matcher": "", "hooks": [{"type": "command", "command": "mib hook session-start"}]}],
            "SessionEnd":   [{"matcher": "", "hooks": [{"type": "command", "command": "mib hook session-end"}]}],
        }
    }
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(settings))
    with patch("mib.doctor.checks.Path", side_effect=lambda *a: tmp_path.joinpath(*a) if a == (Path.home(), ".claude", "settings.json") else Path(*a)):
        pass  # Just test the logic directly by patching home
    with patch("pathlib.Path.home", return_value=tmp_path):
        (tmp_path / ".claude").mkdir()
        (tmp_path / ".claude" / "settings.json").write_text(json.dumps(settings))
        result = check_hooks_installed()
    assert result["status"] == "PASS"


def test_hooks_installed_warn_missing_settings(tmp_path):
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_hooks_installed()
    assert result["status"] == "WARN"
    assert "not found" in result["detail"]


def test_hooks_installed_warn_missing_hook(tmp_path):
    settings = {"hooks": {"SessionStart": [{"matcher": "", "hooks": [{"type": "command", "command": "mib hook session-start"}]}]}}
    with patch("pathlib.Path.home", return_value=tmp_path):
        (tmp_path / ".claude").mkdir()
        (tmp_path / ".claude" / "settings.json").write_text(json.dumps(settings))
        result = check_hooks_installed()
    assert result["status"] == "WARN"
    assert "SessionEnd" in result["detail"]


# ── check_model_reachable ─────────────────────────────────────────────────────

def test_model_reachable_skip_without_llm():
    result = check_model_reachable(llm_client=None)
    assert result["status"] == "SKIP"


def test_model_reachable_pass_with_mock_llm():
    llm = MagicMock()
    mock_content = MagicMock()
    mock_content.text = "pong"
    mock_response = MagicMock()
    mock_response.content = [mock_content]
    llm.messages.create.return_value = mock_response
    result = check_model_reachable(llm_client=llm)
    assert result["status"] == "PASS"


def test_model_reachable_fail_on_exception():
    llm = MagicMock()
    llm.messages.create.side_effect = ConnectionError("timeout")
    result = check_model_reachable(llm_client=llm)
    assert result["status"] == "FAIL"
    assert "timeout" in result["detail"]


# ── check_yaml_integrity ──────────────────────────────────────────────────────

def test_yaml_integrity_pass(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "archive").mkdir()
    (agent_dir / "telemetry").mkdir()

    entry = make_entry("k-1", MemoryType.KNOWLEDGE, "test", 0.80)
    data = [entry.model_dump(mode="json")]
    (agent_dir / "knowledge.yaml").write_text(yaml.dump(data), encoding="utf-8")

    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_yaml_integrity()
    assert result["status"] == "PASS"
    assert "1 active entries" in result["detail"]


def test_yaml_integrity_fail_on_corrupt(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "archive").mkdir()
    (agent_dir / "telemetry").mkdir()

    (agent_dir / "knowledge.yaml").write_text(
        yaml.dump([{"id": "bad", "type": "knowledge", "confidence": 9.9}]),
        encoding="utf-8",
    )
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_yaml_integrity()
    assert result["status"] == "FAIL"


# ── check_archive_size ────────────────────────────────────────────────────────

def test_archive_size_pass(tmp_path):
    archive_dir = tmp_path / ".mib" / "agents" / "user" / "archive"
    archive_dir.mkdir(parents=True)
    (archive_dir / "2026-01.yaml").write_text("small", encoding="utf-8")
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_archive_size()
    assert result["status"] == "PASS"


def test_archive_size_warn(tmp_path):
    archive_dir = tmp_path / ".mib" / "agents" / "user" / "archive"
    archive_dir.mkdir(parents=True)
    # Write > 10 MB
    (archive_dir / "big.yaml").write_bytes(b"x" * (11 * 1024 * 1024))
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_archive_size()
    assert result["status"] == "WARN"
    assert "MB" in result["detail"]


# ── check_neuralyzation_age ───────────────────────────────────────────────────

def test_neuralyzation_age_pass(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "archive").mkdir()
    telemetry = agent_dir / "telemetry"
    telemetry.mkdir()
    log = [
        {"neuralyzation": True, "session": "2026-06-20"},
        {"adjustments": [], "session": "2026-06-21"},
        {"adjustments": [], "session": "2026-06-22"},
    ]
    (telemetry / "learn_log.yaml").write_text(yaml.dump(log), encoding="utf-8")
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_neuralyzation_age()
    assert result["status"] == "PASS"
    assert "2 sessions" in result["detail"]


def test_neuralyzation_age_warn_stale(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "archive").mkdir()
    telemetry = agent_dir / "telemetry"
    telemetry.mkdir()
    # 25 sessions, no neuralyzation ever
    log = [{"adjustments": [], "session": f"2026-06-{i:02d}"} for i in range(1, 26)]
    (telemetry / "learn_log.yaml").write_text(yaml.dump(log), encoding="utf-8")
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_neuralyzation_age()
    assert result["status"] == "WARN"


# ── check_identity_axes_orphan ────────────────────────────────────────────────

def test_identity_axes_orphan_pass_when_absent(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_identity_axes_orphan()
    assert result["status"] == "PASS"


def test_identity_axes_orphan_warn_when_present(tmp_path):
    agent_dir = tmp_path / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True)
    (agent_dir / "identity_axes.yaml").write_text("technical: {content: dev}", encoding="utf-8")
    with patch("pathlib.Path.home", return_value=tmp_path):
        result = check_identity_axes_orphan()
    assert result["status"] == "WARN"


# ── check_recent_errors ───────────────────────────────────────────────────────

def test_recent_errors_pass_no_file(tmp_path):
    with patch("mib.doctor.checks.recent_error", return_value=False):
        result = check_recent_errors()
    assert result["status"] == "PASS"


def test_recent_errors_warn_recent_file(tmp_path):
    with patch("mib.doctor.checks.recent_error", return_value=True):
        result = check_recent_errors()
    assert result["status"] == "WARN"


# ── run_all ───────────────────────────────────────────────────────────────────

def test_run_all_returns_list(tmp_path):
    with patch("pathlib.Path.home", return_value=tmp_path):
        results = run_all(agent="user", llm_client=None)
    assert isinstance(results, list)
    assert len(results) == 7
    assert all("name" in r and "status" in r and "detail" in r for r in results)
