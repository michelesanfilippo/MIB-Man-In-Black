"""
Tests for mib.commands.transcript.build_transcript_from_jsonl.

Exercises slug derivation, glob fallback, malformed JSON tolerance, and the
three content-encoding formats Claude Code emits.
"""
from __future__ import annotations
import json
from pathlib import Path

from mib.commands.transcript import build_transcript_from_jsonl


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r) for r in records),
        encoding="utf-8",
    )


def test_returns_empty_when_session_id_missing(tmp_path):
    assert build_transcript_from_jsonl("", "/some/dir", projects_root=tmp_path) == ""


def test_returns_empty_when_jsonl_not_found(tmp_path):
    out = build_transcript_from_jsonl("missing-id", "/some/dir", projects_root=tmp_path)
    assert out == ""


def test_reconstructs_simple_user_assistant_turns(tmp_path):
    session_id = "abc123"
    cwd = "/proj"
    slug = cwd.replace("/", "-").lstrip("-")
    jsonl = tmp_path / slug / f"{session_id}.jsonl"
    _write_jsonl(jsonl, [
        {"message": {"role": "user", "content": "Hello"}},
        {"message": {"role": "assistant", "content": "Hi there"}},
    ])

    out = build_transcript_from_jsonl(session_id, cwd, projects_root=tmp_path)
    assert "Human: Hello" in out
    assert "Assistant: Hi there" in out


def test_handles_content_block_list(tmp_path):
    session_id = "xyz"
    cwd = "/proj"
    slug = cwd.replace("/", "-").lstrip("-")
    jsonl = tmp_path / slug / f"{session_id}.jsonl"
    _write_jsonl(jsonl, [
        {"message": {"role": "user", "content": [
            {"type": "text", "text": "Part 1"},
            {"type": "tool_use", "id": "t1"},
            {"type": "text", "text": "Part 2"},
        ]}},
    ])

    out = build_transcript_from_jsonl(session_id, cwd, projects_root=tmp_path)
    assert "Part 1" in out
    assert "Part 2" in out
    assert "tool_use" not in out


def test_skips_malformed_json_lines(tmp_path):
    session_id = "broken"
    cwd = "/proj"
    slug = cwd.replace("/", "-").lstrip("-")
    jsonl = tmp_path / slug / f"{session_id}.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(
        json.dumps({"message": {"role": "user", "content": "Valid"}}) + "\n"
        "{this is not json}\n"
        + json.dumps({"message": {"role": "assistant", "content": "Also valid"}}),
        encoding="utf-8",
    )

    out = build_transcript_from_jsonl(session_id, cwd, projects_root=tmp_path)
    assert "Human: Valid" in out
    assert "Assistant: Also valid" in out


def test_skips_non_user_assistant_roles(tmp_path):
    session_id = "roles"
    cwd = "/proj"
    slug = cwd.replace("/", "-").lstrip("-")
    jsonl = tmp_path / slug / f"{session_id}.jsonl"
    _write_jsonl(jsonl, [
        {"message": {"role": "system", "content": "ignored"}},
        {"message": {"role": "user", "content": "kept"}},
    ])

    out = build_transcript_from_jsonl(session_id, cwd, projects_root=tmp_path)
    assert "ignored" not in out
    assert "Human: kept" in out


def test_glob_fallback_when_slug_mismatch(tmp_path):
    session_id = "fallback"
    # cwd doesn't match the actual slug — must still find via rglob
    actual_dir = tmp_path / "different-slug"
    jsonl = actual_dir / f"{session_id}.jsonl"
    _write_jsonl(jsonl, [
        {"message": {"role": "user", "content": "Found via fallback"}},
    ])

    out = build_transcript_from_jsonl(session_id, "/wrong/cwd", projects_root=tmp_path)
    assert "Found via fallback" in out


def test_empty_text_content_is_dropped(tmp_path):
    session_id = "empty"
    cwd = "/proj"
    slug = cwd.replace("/", "-").lstrip("-")
    jsonl = tmp_path / slug / f"{session_id}.jsonl"
    _write_jsonl(jsonl, [
        {"message": {"role": "user", "content": "   "}},
        {"message": {"role": "assistant", "content": "real reply"}},
    ])

    out = build_transcript_from_jsonl(session_id, cwd, projects_root=tmp_path)
    assert "Human:" not in out
    assert "Assistant: real reply" in out
