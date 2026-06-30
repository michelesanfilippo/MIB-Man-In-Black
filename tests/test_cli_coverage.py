"""
Targeted CLI coverage tests — fills gaps identified in cli.py at 45%.

Focus areas:
- setup command (all provider branches via CliRunner input simulation)
- _write_last_report (success + error paths)
- hook session-end (with/without transcript, error handling)
- install --hook claude-code / copilot
- set-statusbar (claude / copilot / auto-detect)
- copilot-sync (with .github/ dir, without)
- merge error paths (missing fork, missing origin snapshot)
- status-line with warns / error path
"""
from __future__ import annotations
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from mib.cli import main


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated home + banner suppressed."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("MIB_NO_BANNER", "1")
    real_home = Path.home
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    yield fake_home
    monkeypatch.setattr(Path, "home", staticmethod(real_home))


def _init(runner, home):
    runner.invoke(main, ["init", "--agent", "user"])


# ── setup command ─────────────────────────────────────────────────────────────

def test_setup_skip_provider(runner, home):
    result = runner.invoke(main, ["setup"], input="skip\nn\nn\n")
    assert result.exit_code == 0
    assert "MIB is active" in result.output


def test_setup_anthropic_key_from_env(runner, home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    result = runner.invoke(main, ["setup"], input="anthropic\nn\nn\n")
    assert result.exit_code == 0
    assert "already set" in result.output


def test_setup_anthropic_no_key_falls_back(runner, home):
    result = runner.invoke(main, ["setup"], input="anthropic\n\nn\nn\n")
    assert result.exit_code == 0
    assert "local-only" in result.output.lower() or "falling back" in result.output.lower()


def test_setup_bedrock_from_env(runner, home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://gateway.example.com")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok123")
    result = runner.invoke(main, ["setup"], input="bedrock-gateway\nn\nn\n")
    assert result.exit_code == 0
    assert "already set" in result.output


def test_setup_bedrock_incomplete_falls_back(runner, home):
    result = runner.invoke(main, ["setup"], input="bedrock-gateway\n\n\nn\nn\n")
    assert result.exit_code == 0


def test_setup_ollama_provider(runner, home):
    with patch("mib.providers.ollama.OllamaClient.is_available", return_value=False):
        result = runner.invoke(
            main, ["setup"],
            input="ollama\nhttp://localhost:11434\nllama3.1:8b\nn\nn\n"
        )
    assert result.exit_code == 0


# ── _write_last_report ────────────────────────────────────────────────────────

def test_write_last_report_success(home):
    from mib.cli import _write_last_report
    (home / ".mib" / "agents" / "user").mkdir(parents=True, exist_ok=True)
    report = MagicMock(health_score=80, coherence_score=75,
                       pending_conflicts=0, promotions_available=1)
    _write_last_report("user", report)
    p = home / ".mib" / "agents" / "user" / "last_report.json"
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["health_score"] == 80
    assert data["pipeline_error"] is False


def test_write_last_report_error_path(home):
    from mib.cli import _write_last_report
    agent_dir = home / ".mib" / "agents" / "user"
    agent_dir.mkdir(parents=True, exist_ok=True)
    # Write a previous report first
    prev = {"health_score": 70, "coherence_score": 65}
    (agent_dir / "last_report.json").write_text(json.dumps(prev), encoding="utf-8")
    _write_last_report("user", report=None, error="Something went wrong")
    data = json.loads((agent_dir / "last_report.json").read_text())
    assert data["pipeline_error"] is True
    assert "Something went wrong" in data["pipeline_error_message"]
    assert data["health_score"] == 70  # preserved from previous


def test_write_last_report_error_no_previous(home):
    from mib.cli import _write_last_report
    (home / ".mib" / "agents" / "user").mkdir(parents=True, exist_ok=True)
    _write_last_report("user", report=None, error="Cold start error")
    p = home / ".mib" / "agents" / "user" / "last_report.json"
    assert p.exists()
    data = json.loads(p.read_text())
    assert data["pipeline_error"] is True


# ── hook session-end ──────────────────────────────────────────────────────────

def test_hook_session_end_with_transcript(runner, home):
    _init(runner, home)
    result = runner.invoke(
        main,
        ["hook", "session-end", "--transcript", "Human: hi\nAssistant: hello"]
    )
    assert result.exit_code == 0


def test_hook_session_end_without_transcript(runner, home):
    _init(runner, home)
    # No transcript, no stdin payload — should still complete gracefully
    result = runner.invoke(main, ["hook", "session-end"])
    assert result.exit_code == 0


def test_hook_session_end_refreshes_copilot_instructions(runner, home, tmp_path):
    _init(runner, home)
    # Create a .github/copilot-instructions.md in a fake cwd
    fake_cwd = tmp_path / "myproject"
    fake_cwd.mkdir()
    (fake_cwd / ".github").mkdir()
    (fake_cwd / ".github" / "copilot-instructions.md").write_text("old", encoding="utf-8")

    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(
            main,
            ["hook", "session-end", "--transcript", "Human: hello"]
        )
    assert result.exit_code == 0
    updated = (fake_cwd / ".github" / "copilot-instructions.md").read_text()
    assert "MIB DNA" in updated


def test_hook_session_end_handles_exception(runner, home, monkeypatch):
    _init(runner, home)
    # Force session_end to raise — the hook must not crash with a non-zero exit
    with patch("mib.core.engine.MIB.session_end", side_effect=RuntimeError("boom")):
        result = runner.invoke(
            main,
            ["hook", "session-end", "--transcript", "Human: hi"]
        )
    assert result.exit_code == 0


# ── install --hook ────────────────────────────────────────────────────────────

def test_install_claude_code_creates_settings(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "proj"
    fake_cwd.mkdir()
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["install", "--hook", "claude-code"])
    assert result.exit_code == 0
    settings = fake_cwd / ".claude" / "settings.json"
    assert settings.exists()
    data = json.loads(settings.read_text())
    assert "SessionStart" in data["hooks"]
    assert "SessionEnd" in data["hooks"]
    assert "mib" in data["mcpServers"]


def test_install_claude_code_merges_existing_settings(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "proj"
    (fake_cwd / ".claude").mkdir(parents=True)
    existing = {"theme": "dark", "hooks": {}}
    (fake_cwd / ".claude" / "settings.json").write_text(json.dumps(existing), encoding="utf-8")
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["install", "--hook", "claude-code"])
    assert result.exit_code == 0
    data = json.loads((fake_cwd / ".claude" / "settings.json").read_text())
    assert data["theme"] == "dark"  # existing key preserved
    assert "SessionStart" in data["hooks"]


def test_install_copilot_creates_settings(runner, home):
    _init(runner, home)
    result = runner.invoke(main, ["install", "--hook", "copilot"])
    assert result.exit_code == 0
    settings = home / ".copilot" / "settings.json"
    assert settings.exists()
    data = json.loads(settings.read_text())
    assert "SessionStart" in data["hooks"]
    assert "Stop" in data["hooks"]


def test_install_copilot_writes_instructions_when_github_exists(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "proj"
    (fake_cwd / ".github").mkdir(parents=True)
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["install", "--hook", "copilot"])
    assert result.exit_code == 0
    instructions = fake_cwd / ".github" / "copilot-instructions.md"
    assert instructions.exists(), "copilot-instructions.md must be written at install time"
    assert "MIB DNA" in instructions.read_text()


def test_install_copilot_warns_when_no_github_dir(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "nongit"
    fake_cwd.mkdir()
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["install", "--hook", "copilot"])
    assert result.exit_code == 0
    assert "copilot-sync" in result.output


# ── set-statusbar ─────────────────────────────────────────────────────────────

def test_set_statusbar_claude_editor(runner, home):
    _init(runner, home)
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    result = runner.invoke(main, ["set-statusbar", "--editor", "claude"])
    assert result.exit_code == 0
    settings = home / ".claude" / "settings.json"
    assert settings.exists()
    data = json.loads(settings.read_text())
    assert "statusLine" in data


def test_set_statusbar_copilot_editor(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "proj"
    (fake_cwd / ".github").mkdir(parents=True)
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["set-statusbar", "--editor", "copilot"])
    assert result.exit_code == 0


def test_set_statusbar_auto_detects_claude(runner, home):
    _init(runner, home)
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    result = runner.invoke(main, ["set-statusbar", "--editor", "auto"])
    assert result.exit_code == 0
    data = json.loads((home / ".claude" / "settings.json").read_text())
    assert "statusLine" in data


def test_set_statusbar_auto_no_editor_found(runner, home):
    _init(runner, home)
    result = runner.invoke(main, ["set-statusbar", "--editor", "auto"])
    assert result.exit_code == 0
    assert "auto-detect" in result.output.lower() or "manually" in result.output.lower()


# ── copilot-sync ──────────────────────────────────────────────────────────────

def test_copilot_sync_with_github_dir(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "proj"
    (fake_cwd / ".github").mkdir(parents=True)
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(
            main,
            ["copilot-sync", "--transcript", "Human: hello\nAssistant: hi"]
        )
    assert result.exit_code == 0
    assert (fake_cwd / ".github" / "copilot-instructions.md").exists()


def test_copilot_sync_without_github_dir(runner, home, tmp_path):
    _init(runner, home)
    fake_cwd = tmp_path / "no_git_proj"
    fake_cwd.mkdir()
    with patch("mib.cli.Path.cwd", return_value=fake_cwd):
        result = runner.invoke(main, ["copilot-sync"])
    assert result.exit_code == 0
    assert "No .github/" in result.output or "Skipping" in result.output


# ── status-line warnings / error ─────────────────────────────────────────────

def test_status_line_shows_conflict_warn(runner, home):
    _init(runner, home)
    mock_report = MagicMock(
        health_score=75, coherence_score=80,
        pending_conflicts=2, promotions_available=0,
        trigger_score=MagicMock(total=0.2, should_fire=False),
    )
    with patch("mib.core.engine.MIB.status", return_value=mock_report):
        result = runner.invoke(main, ["status-line"])
    assert result.exit_code == 0
    assert "⚑2" in result.output


def test_status_line_shows_promotion_warn(runner, home):
    _init(runner, home)
    mock_report = MagicMock(
        health_score=75, coherence_score=80,
        pending_conflicts=0, promotions_available=3,
        trigger_score=MagicMock(total=0.2, should_fire=False),
    )
    with patch("mib.core.engine.MIB.status", return_value=mock_report):
        result = runner.invoke(main, ["status-line"])
    assert result.exit_code == 0
    assert "↑3" in result.output


def test_status_line_error_fallback(runner, home):
    _init(runner, home)
    with patch("mib.core.engine.MIB.status", side_effect=RuntimeError("db error")):
        result = runner.invoke(main, ["status-line"])
    assert result.exit_code == 0
    assert "MIB" in result.output


# ── merge error paths ─────────────────────────────────────────────────────────

def test_merge_missing_fork(runner, home):
    _init(runner, home)
    result = runner.invoke(main, ["merge", "nonexistent-fork"])
    assert result.exit_code != 0


def test_merge_missing_origin_snapshot(runner, home):
    _init(runner, home)
    # Create fork dir without _origin_snapshot
    fork_dir = home / ".mib" / "agents" / "my-fork"
    fork_dir.mkdir(parents=True)
    result = runner.invoke(main, ["merge", "my-fork"])
    assert result.exit_code != 0


# ── restore error path ────────────────────────────────────────────────────────

def test_restore_missing_snapshot(runner, home):
    _init(runner, home)
    result = runner.invoke(main, ["restore", "--date", "2020-01-01"])
    assert result.exit_code != 0
    assert "not found" in result.output.lower() or "Snapshot" in result.output


# ── setup suggests doctor (now runs automatically) ────────────────────────────

def test_setup_runs_doctor_automatically(runner, home):
    result = runner.invoke(main, ["setup"], input="skip\nn\nn\n")
    assert result.exit_code == 0
    # doctor output includes at least one check result
    assert "hooks_installed" in result.output or "PASS" in result.output or "WARN" in result.output


# ── setup auto-detect hooks ───────────────────────────────────────────────────

def test_setup_installs_hooks_automatically_when_claude_detected(runner, home):
    """When ~/.claude exists, setup installs hooks without prompting the user."""
    (home / ".claude").mkdir()
    # provider=skip, then "n" for the Copilot confirm (no ~/.copilot detected)
    result = runner.invoke(main, ["setup"], input="skip\nn\n")
    assert result.exit_code == 0
    # Confirm hooks were installed via output (hooks go to cwd/.claude/settings.json)
    assert "MIB hooks installed" in result.output
    assert "Claude Code" in result.output


def test_setup_installs_statusbar_automatically_when_claude_detected(runner, home):
    """When ~/.claude exists, setup configures statusLine in ~/.claude/settings.json."""
    (home / ".claude").mkdir()
    result = runner.invoke(main, ["setup"], input="skip\nn\n")
    assert result.exit_code == 0
    # statusLine goes to the global ~/.claude/settings.json (patched via home fixture)
    settings = home / ".claude" / "settings.json"
    assert settings.exists()
    data = json.loads(settings.read_text())
    assert "statusLine" in data
    assert data["statusLine"]["type"] == "command"
    assert "statusbar" in data["statusLine"]["command"]


def test_setup_asks_confirmation_when_no_editor_detected(runner, home):
    """When no editor is detected, setup prompts before installing hooks."""
    result = runner.invoke(main, ["setup"], input="skip\nn\nn\n")
    assert result.exit_code == 0
    # User declined both prompts — hooks were not installed
    assert "MIB hooks installed" not in result.output


# ── session_end lock timeout message ──────────────────────────────────────────

def test_session_end_lock_timeout_raises_clear_message(home):
    from mib.core.engine import MIB
    import pytest

    mib = MIB(agent="user", base_dir=home / ".mib", llm_client=None)
    (home / ".mib" / "agents" / "user").mkdir(parents=True, exist_ok=True)

    # Mock file_lock to raise TimeoutError directly — avoids platform-specific
    # threading/fcntl issues while still covering the except branch in engine.py
    with patch("mib.core.engine.file_lock", side_effect=TimeoutError("lock busy")):
        with pytest.raises(TimeoutError) as exc_info:
            mib.session_end(events=[], session_transcript="")

    assert "MIB could not acquire" in str(exc_info.value)
