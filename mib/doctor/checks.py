"""
Self-check functions for `mib doctor`.

Each function returns a dict with:
  - name: str
  - status: "PASS" | "WARN" | "FAIL" | "SKIP"
  - detail: str
"""
from __future__ import annotations
import json
import os
from pathlib import Path

import yaml

from mib.core.models import MemoryEntry, MemoryType
from mib.utils.logging import recent_error


def check_hooks_installed(agent: str = "user") -> dict:
    """Check that Claude Code SessionStart/SessionEnd hooks point to mib."""
    settings_path = Path.home() / ".claude" / "settings.json"
    if not settings_path.exists():
        return {
            "name": "hooks_installed",
            "status": "WARN",
            "detail": f"{settings_path} not found — run `mib install --hook claude-code`",
        }
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"name": "hooks_installed", "status": "FAIL", "detail": f"Cannot parse settings.json: {e}"}

    hooks = settings.get("hooks", {})
    missing = []
    for event in ("SessionStart", "SessionEnd"):
        entries = hooks.get(event, [])
        found = any(
            "mib" in h.get("command", "")
            for block in entries
            for h in block.get("hooks", [block]) if isinstance(h, dict)
        )
        if not found:
            missing.append(event)

    if missing:
        return {
            "name": "hooks_installed",
            "status": "WARN",
            "detail": f"Missing hooks for: {', '.join(missing)} — run `mib install --hook claude-code`",
        }
    return {"name": "hooks_installed", "status": "PASS", "detail": "SessionStart and SessionEnd hooks registered"}


def check_model_reachable(llm_client=None) -> dict:
    """Ping the configured LLM with a minimal call."""
    if llm_client is None:
        return {"name": "model_reachable", "status": "SKIP", "detail": "Running in local-only mode (no LLM configured)"}
    try:
        resp = llm_client.messages.create(
            model=_get_model(),
            max_tokens=10,
            messages=[{"role": "user", "content": "ping"}],
        )
        _ = resp.content[0].text
        return {"name": "model_reachable", "status": "PASS", "detail": f"LLM responded OK (model: {_get_model()})"}
    except Exception as e:
        return {"name": "model_reachable", "status": "FAIL", "detail": f"LLM unreachable: {e}"}


def check_yaml_integrity(agent: str = "user") -> dict:
    """Parse every active YAML file and count invalid entries."""
    from mib.memory.store import TYPE_FILES
    agent_dir = Path.home() / ".mib" / "agents" / agent
    if not agent_dir.exists():
        return {"name": "yaml_integrity", "status": "WARN", "detail": f"Agent dir not found: {agent_dir}"}

    total = 0
    invalid_files = []
    for mem_type, filename in TYPE_FILES.items():
        filepath = agent_dir / filename
        if not filepath.exists():
            continue
        try:
            raw = yaml.safe_load(filepath.read_text(encoding="utf-8")) or []
        except yaml.YAMLError as e:
            invalid_files.append(f"{filename} (YAML parse error: {e})")
            continue
        for item in raw:
            total += 1
            try:
                MemoryEntry(**item)
            except Exception as e:
                invalid_files.append(f"{filename}: {item.get('id', '?')} — {e}")

    if invalid_files:
        detail = f"{len(invalid_files)} invalid entries: " + "; ".join(invalid_files[:3])
        if len(invalid_files) > 3:
            detail += f" (+{len(invalid_files) - 3} more)"
        return {"name": "yaml_integrity", "status": "FAIL", "detail": detail}
    return {"name": "yaml_integrity", "status": "PASS", "detail": f"All {total} active entries parse correctly"}


def check_archive_size(agent: str = "user") -> dict:
    """Warn if archive exceeds 10 MB."""
    archive_dir = Path.home() / ".mib" / "agents" / agent / "archive"
    if not archive_dir.exists():
        return {"name": "archive_size", "status": "PASS", "detail": "No archive directory"}
    size = sum(f.stat().st_size for f in archive_dir.glob("*.yaml") if f.is_file())
    mb = size / (1024 * 1024)
    if mb > 10:
        return {"name": "archive_size", "status": "WARN", "detail": f"Archive is {mb:.1f} MB — consider running `mib neuralyze`"}
    return {"name": "archive_size", "status": "PASS", "detail": f"Archive size: {mb:.2f} MB"}


def check_neuralyzation_age(agent: str = "user") -> dict:
    """Warn if more than 20 sessions have passed without neuralyzation."""
    from mib.memory.store import MemoryStore
    agent_dir = Path.home() / ".mib" / "agents" / agent
    if not agent_dir.exists():
        return {"name": "neuralyzation_age", "status": "SKIP", "detail": "Agent not initialized"}
    store = MemoryStore(agent_dir)
    sessions = store.sessions_since_last_neuralyzation()
    if sessions >= 99:
        return {"name": "neuralyzation_age", "status": "WARN", "detail": "No neuralyzation ever run — run `mib neuralyze`"}
    if sessions > 20:
        return {"name": "neuralyzation_age", "status": "WARN", "detail": f"{sessions} sessions since last neuralyzation — run `mib neuralyze`"}
    return {"name": "neuralyzation_age", "status": "PASS", "detail": f"{sessions} sessions since last neuralyzation"}


def check_identity_axes_orphan(agent: str = "user") -> dict:
    """Warn if identity_axes.yaml exists but is not used in context injection."""
    axes_path = Path.home() / ".mib" / "agents" / agent / "identity_axes.yaml"
    if not axes_path.exists():
        return {"name": "identity_axes_orphan", "status": "PASS", "detail": "No identity_axes.yaml (expected)"}
    return {
        "name": "identity_axes_orphan",
        "status": "WARN",
        "detail": (
            "identity_axes.yaml exists but is not injected into context. "
            "IdentityInference spends LLM tokens writing data nobody reads. "
            "Set config.inject_identity_axes=true or disable identity inference."
        ),
    }


def check_recent_errors() -> dict:
    """Flag if mib_error.log was written in the last hour."""
    if recent_error(within_hours=1):
        return {
            "name": "recent_errors",
            "status": "WARN",
            "detail": "mib_error.log modified in the last hour — check ~/.mib/mib_error.log",
        }
    return {"name": "recent_errors", "status": "PASS", "detail": "No recent errors"}


def _get_model() -> str:
    try:
        from mib.config import load_config
        return load_config().model
    except Exception:
        return "claude-haiku-4-5-20251001"


def run_all(agent: str = "user", llm_client=None) -> list[dict]:
    return [
        check_hooks_installed(agent),
        check_model_reachable(llm_client),
        check_yaml_integrity(agent),
        check_archive_size(agent),
        check_neuralyzation_age(agent),
        check_identity_axes_orphan(agent),
        check_recent_errors(),
    ]
