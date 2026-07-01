"""
Tests for `mib add` — manual DNA entry insertion.
"""
from __future__ import annotations
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from mib.cli import main


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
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


@pytest.fixture
def init_agent(runner, isolated_home):
    runner.invoke(main, ["init", "--agent", "user"])
    return isolated_home


# ── basic success ─────────────────────────────────────────────────────────────

def test_add_default_type_exits_zero(runner, init_agent):
    result = runner.invoke(main, ["add", "user prefers short answers"])
    assert result.exit_code == 0


def test_add_creates_entry_in_store(runner, init_agent):
    runner.invoke(main, ["add", "user prefers short answers"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "knowledge.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    assert any("short answers" in e["content"] for e in entries)


def test_add_identity_type(runner, init_agent):
    result = runner.invoke(main, ["add", "Senior Java developer", "--type", "identity"])
    assert result.exit_code == 0
    yaml_path = init_agent / ".mib" / "agents" / "user" / "identity.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    assert any("Senior Java developer" in e["content"] for e in entries)


def test_add_custom_confidence(runner, init_agent):
    runner.invoke(main, ["add", "uses Docker", "--type", "fact", "--confidence", "0.95"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "facts.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    entry = next(e for e in entries if "Docker" in e["content"])
    assert abs(entry["confidence"] - 0.95) < 0.001


def test_add_protected_flag(runner, init_agent):
    runner.invoke(main, ["add", "never push to main", "--type", "constraint", "--protected"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "constraints.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    entry = next(e for e in entries if "push to main" in e["content"])
    assert entry["protected"] is True
    assert entry["protected_by"] == "user"


def test_add_output_confirms_id(runner, init_agent):
    result = runner.invoke(main, ["add", "uses Kafka", "--type", "knowledge"])
    assert "kno-" in result.output
    assert "Kafka" in result.output


# ── multiple entries accumulate ───────────────────────────────────────────────

def test_add_multiple_entries_accumulate(runner, init_agent):
    runner.invoke(main, ["add", "entry one", "--type", "preference"])
    runner.invoke(main, ["add", "entry two", "--type", "preference"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "preferences.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    contents = [e["content"] for e in entries]
    assert "entry one" in contents
    assert "entry two" in contents


# ── edge cases ────────────────────────────────────────────────────────────────

def test_add_invalid_type_exits_nonzero(runner, init_agent):
    result = runner.invoke(main, ["add", "some content", "--type", "bogus"])
    assert result.exit_code != 0


def test_add_confidence_clamped_high(runner, init_agent):
    runner.invoke(main, ["add", "high conf entry", "--confidence", "1.5"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "knowledge.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    entry = next(e for e in entries if "high conf entry" in e["content"])
    assert entry["confidence"] <= 1.0


def test_add_confidence_clamped_low(runner, init_agent):
    runner.invoke(main, ["add", "low conf entry", "--confidence", "-0.5"])
    yaml_path = init_agent / ".mib" / "agents" / "user" / "knowledge.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    entry = next(e for e in entries if "low conf entry" in e["content"])
    assert entry["confidence"] >= 0.0


def test_add_custom_agent(runner, isolated_home, monkeypatch):
    monkeypatch.setenv("MIB_NO_BANNER", "1")
    runner.invoke(main, ["init", "--agent", "leo"])
    result = runner.invoke(main, ["add", "Leo identity entry", "--type", "identity", "--agent", "leo"])
    assert result.exit_code == 0
    yaml_path = isolated_home / ".mib" / "agents" / "leo" / "identity.yaml"
    entries = yaml.safe_load(yaml_path.read_text())
    assert any("Leo identity entry" in e["content"] for e in entries)
