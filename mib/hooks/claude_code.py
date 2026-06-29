"""
Claude Code hook integration helpers.
Reads stdin JSON payload from Claude Code hooks and outputs the correct format.
"""
from __future__ import annotations
import json
import sys
from typing import Optional


def read_hook_payload() -> dict:
    """Read the JSON payload Claude Code pipes to hook commands via stdin.

    The payload is read in full — large `cwd`, `transcript_path` or embedded
    MCP metadata can easily exceed a few KB, so capping the read truncates
    valid JSON and breaks downstream parsing.
    """
    try:
        if not sys.stdin.isatty():
            raw = sys.stdin.read()
            if raw and raw.strip():
                return json.loads(raw)
    except Exception:
        pass
    return {}


def emit_session_start_output(additional_context: str) -> None:
    """Emit the hookSpecificOutput format expected by Claude Code SessionStart."""
    output = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": additional_context,
        }
    }
    print(json.dumps(output), flush=True)


def emit_status_line(health: int, coherence: int) -> None:
    """Write a compact status line to stderr (visible in Claude Code status bar)."""
    print(f"MIB  H:{health}  C:{coherence}", file=sys.stderr, flush=True)


def extract_topic_from_payload(payload: dict) -> Optional[str]:
    """Try to extract a session topic hint from the Claude Code hook payload."""
    return (
        payload.get("workspace", {}).get("current_dir")
        or payload.get("context", {}).get("topic")
    )
