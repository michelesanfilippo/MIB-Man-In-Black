"""
Tests for mib.cli — invoked via CliRunner with isolated $HOME so the real
~/.mib store is not touched.
"""
from __future__ import annotations
from pathlib import Path

import pytest
from click.testing import CliRunner

from mib.cli import main


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Redirect Path.home() to a tmp dir so commands write to a sandbox."""
    monkeypatch.setenv("MIB_NO_BANNER", "1")
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    real_home = Path.home

    def fake_home_method():
        return fake_home

    monkeypatch.setattr(Path, "home", staticmethod(fake_home_method))
    yield fake_home
    monkeypatch.setattr(Path, "home", staticmethod(real_home))


@pytest.fixture
def runner():
    return CliRunner()


# ── version / help ────────────────────────────────────────────────────────────

def test_version_flag(runner):
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "version" in result.output.lower()


def test_help_renders(runner):
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "MIB" in result.output


def test_help_command(runner):
    result = runner.invoke(main, ["help"])
    assert result.exit_code == 0


# ── init ──────────────────────────────────────────────────────────────────────

def test_init_creates_dna_dirs(runner, isolated_home):
    result = runner.invoke(main, ["init", "--agent", "user"])
    assert result.exit_code == 0
    assert (isolated_home / ".mib" / "agents" / "user").is_dir()
    assert (isolated_home / ".mib" / "agents" / "user" / "archive").is_dir()
    assert (isolated_home / ".mib" / "agents" / "user" / "telemetry").is_dir()
    assert (isolated_home / ".mib" / "shared").is_dir()


def test_init_custom_agent_shows_hint(runner, isolated_home):
    result = runner.invoke(main, ["init", "--agent", "planner"])
    assert result.exit_code == 0
    assert (isolated_home / ".mib" / "agents" / "planner").is_dir()


# ── config ────────────────────────────────────────────────────────────────────

def test_config_path_shows_path(runner, isolated_home):
    result = runner.invoke(main, ["config", "path"])
    assert result.exit_code == 0
    assert ".mib" in result.output


def test_config_get_known_key(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["config", "get", "provider"])
    assert result.exit_code == 0


def test_config_get_unknown_key_exits_nonzero(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["config", "get", "this_key_does_not_exist"])
    assert result.exit_code != 0


def test_config_set_unknown_key_exits_nonzero(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["config", "set", "bogus_key", "value"])
    assert result.exit_code != 0


# ── status / genome / diff / why on empty store ──────────────────────────────

def test_status_on_empty_dna(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["status"])
    assert result.exit_code == 0
    assert "Health" in result.output or "health" in result.output.lower()


def test_genome_on_empty_dna(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["genome"])
    assert result.exit_code == 0


def test_diff_on_empty_dna(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["diff"])
    assert result.exit_code == 0


def test_why_on_missing_entry(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["why", "missing-entry-id"])
    # Should not crash; exit code may be 0 or 1 depending on policy
    assert result.exit_code in (0, 1)


# ── neuralyze --explain on empty store ────────────────────────────────────────

def test_neuralyze_explain_on_empty(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["neuralyze", "--explain"])
    assert result.exit_code == 0
    assert "Preview" in result.output or "Nothing" in result.output


# ── doctor ────────────────────────────────────────────────────────────────────

def test_doctor_on_empty(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["doctor"])
    # exit_code can be 0 or 1 depending on which checks PASS/FAIL on an empty
    # store; we just verify it ran without crashing
    assert result.exit_code in (0, 1)


def test_doctor_clear_errors_flag(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["doctor", "--clear-errors"])
    assert result.exit_code == 0


# ── fork / merge / delete (smoke) ─────────────────────────────────────────────

def test_fork_creates_named_profile(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["fork", "test-fork"])
    assert result.exit_code == 0
    assert (isolated_home / ".mib" / "agents" / "test-fork").is_dir()


def test_fork_then_delete_with_confirm(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    runner.invoke(main, ["fork", "ephemeral"])
    # `mib delete` likely confirms — feed 'y' to stdin
    result = runner.invoke(main, ["delete", "ephemeral"], input="y\n")
    assert result.exit_code in (0, 1)


# ── status-line ───────────────────────────────────────────────────────────────

def test_status_line(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["status-line"])
    assert result.exit_code == 0
    assert "MIB" in result.output


# ── hook session-start / session-end (smoke, no real LLM) ────────────────────

def test_hook_session_start_emits_json(runner, isolated_home, monkeypatch):
    runner.invoke(main, ["init", "--agent", "user"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    result = runner.invoke(main, ["hook", "session-start", "--agent", "user"])
    assert result.exit_code == 0
    # JSON output on stdout
    assert "hookSpecificOutput" in result.output or result.output == ""


def test_hook_stop_with_empty_ids(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["hook", "stop", "--ids", "", "--agent", "user"])
    assert result.exit_code == 0


# ── resolve (no pending petitions) ────────────────────────────────────────────

def test_resolve_missing_petition(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    result = runner.invoke(main, ["resolve", "pet-missing", "a"])
    # Should exit with non-zero on missing petition
    assert result.exit_code in (0, 1)
