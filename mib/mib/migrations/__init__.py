"""
Migration runner for MIB YAML files.

Usage:
    from mib.migrations import migrate_file
    migrate_file(Path("~/.mib/agents/user/knowledge.yaml"))
"""
from __future__ import annotations
from pathlib import Path

import yaml

from mib.utils.atomic import safe_write_text
from mib.migrations import _001_legacy_to_v1

# Ordered list of migration modules — add new ones here
_MIGRATIONS = [_001_legacy_to_v1]


def migrate_file(path: Path) -> bool:
    """
    Run all applicable migrations on `path` in place.
    Creates a backup `path.bak.v0` before the first migration.
    Returns True if any migration was applied.
    """
    if not path.exists():
        return False

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if not isinstance(raw, list):
        return False

    applied = False
    data = raw

    for migration in _MIGRATIONS:
        if migration.applies(data):
            if not applied:
                backup = path.with_suffix(path.suffix + ".bak.v0")
                if not backup.exists():
                    backup.write_text(
                        yaml.dump(data, allow_unicode=True, sort_keys=False),
                        encoding="utf-8",
                    )
            data = migration.migrate(data)
            applied = True

    if applied:
        safe_write_text(path, yaml.dump(data, allow_unicode=True, sort_keys=False))

    return applied


def migrate_agent_dir(agent_dir: Path) -> int:
    """
    Run migrations on all YAML files in an agent directory.
    Returns the number of files migrated.
    """
    from mib.memory.store import TYPE_FILES

    migrated = 0
    for filename in TYPE_FILES.values():
        filepath = agent_dir / filename
        if migrate_file(filepath):
            migrated += 1

    archive_dir = agent_dir / "archive"
    if archive_dir.exists():
        for archive_file in archive_dir.glob("*.yaml"):
            if migrate_file(archive_file):
                migrated += 1

    return migrated
