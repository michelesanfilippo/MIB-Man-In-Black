"""Reconstruct a Human/Assistant transcript from a Claude Code session JSONL.

Claude Code stores every session in ~/.claude/projects/<slug>/<session_id>.jsonl.
Each line is a JSON object; only role=user/assistant blocks contribute to the
plain-text transcript. Tool calls and thinking blocks are skipped.
"""
from __future__ import annotations
import json
from pathlib import Path


def build_transcript_from_jsonl(
    session_id: str,
    cwd: str,
    projects_root: Path | None = None,
) -> str:
    """Return the reconstructed transcript, or empty string if not found.

    Args:
        session_id: The Claude Code session identifier.
        cwd:        The session working directory (used to derive the slug).
        projects_root: Override for the projects directory. Defaults to
                       `~/.claude/projects`.
    """
    if not session_id:
        return ""

    try:
        if projects_root is None:
            projects_root = Path.home() / ".claude" / "projects"

        slug = (
            cwd.replace("\\", "-").replace("/", "-").replace(":", "-").lstrip("-")
            if cwd else None
        )

        candidates: list[Path] = []
        if slug:
            candidates.append(projects_root / slug / f"{session_id}.jsonl")
        candidates += sorted(
            projects_root.rglob(f"{session_id}.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        jsonl_path = next((p for p in candidates if p.exists()), None)
        if not jsonl_path:
            return ""

        return _extract_turns(jsonl_path)

    except Exception:
        return ""


def _extract_turns(jsonl_path: Path) -> str:
    turns: list[str] = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(raw)
        except Exception:
            continue

        msg = obj.get("message", {})
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue

        text = _content_to_text(msg.get("content", ""))
        if text:
            label = "Human" if role == "user" else "Assistant"
            turns.append(f"{label}: {text}")

    return "\n\n".join(turns)


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", "").strip())
        return "\n".join(p for p in parts if p)
    return ""
