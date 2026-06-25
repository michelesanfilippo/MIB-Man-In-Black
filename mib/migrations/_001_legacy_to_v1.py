"""
Migration 001: legacy (bare list) → v1 (list with schema_version per entry).

Legacy format (no version):
    - id: ...
      type: ...
      ...

v1 format:
    - schema_version: 1
      id: ...
      type: ...
      ...
"""
from __future__ import annotations
from pathlib import Path
from typing import Any

import yaml

from mib.utils.atomic import safe_write_text


def applies(raw: Any) -> bool:
    """Return True if the raw YAML content is in legacy format (plain list)."""
    if not isinstance(raw, list):
        return False
    if not raw:
        return False
    # Legacy if first entry is a dict without schema_version
    return isinstance(raw[0], dict) and "schema_version" not in raw[0]


def migrate(raw: list[dict]) -> list[dict]:
    """Add schema_version: 1 to every entry that lacks it."""
    result = []
    for item in raw:
        if isinstance(item, dict) and "schema_version" not in item:
            item = {"schema_version": 1, **item}
        result.append(item)
    return result
