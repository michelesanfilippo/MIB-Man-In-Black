"""
MIB configuration — loaded from ~/.mib/config.yaml with env var fallback.

Priority:
  1. ~/.mib/config.yaml  (explicit user config)
  2. Environment variables (backwards-compat: ANTHROPIC_API_KEY, etc.)
  3. Compiled-in defaults

The config file is optional — existing setups keep working without it.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

import yaml

from mib.utils.atomic import safe_write_text

_CONFIG_PATH = Path.home() / ".mib" / "config.yaml"

DEFAULT_MODEL = "claude-haiku-4-5-20251001"


class MibConfig(BaseModel):
    model: str = DEFAULT_MODEL
    provider: Literal["anthropic", "bedrock", "ollama", "none"] = "none"
    base_url: Optional[str] = None
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    max_tokens_per_call: int = 1200
    inject_identity_axes: bool = False   # wire identity_axes.yaml into context injection
    conflict_strategy: Literal["heuristic", "embedding"] = "heuristic"


_cached: Optional[MibConfig] = None


def load_config(path: Optional[Path] = None) -> MibConfig:
    """
    Load MibConfig from file, then overlay env vars.
    Result is cached in process memory for the session.
    """
    global _cached
    if _cached is not None:
        return _cached

    cfg_path = path or _CONFIG_PATH
    data: dict = {}

    if cfg_path.exists():
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}

    # Env var overlay (backwards-compat)
    if not data.get("provider") or data.get("provider") == "none":
        if os.environ.get("AWS_BEARER_TOKEN_BEDROCK") and os.environ.get("ANTHROPIC_BEDROCK_BASE_URL"):
            data.setdefault("provider", "bedrock")
            data.setdefault("base_url", os.environ["ANTHROPIC_BEDROCK_BASE_URL"])
        elif os.environ.get("ANTHROPIC_API_KEY"):
            data.setdefault("provider", "anthropic")

    _cached = MibConfig(**{k: v for k, v in data.items() if k in MibConfig.model_fields})
    return _cached


def reload_config(path: Optional[Path] = None) -> MibConfig:
    """Force re-read of config file (clears cache)."""
    global _cached
    _cached = None
    return load_config(path)


def save_config(cfg: MibConfig, path: Optional[Path] = None) -> None:
    """Persist config to disk and refresh the in-process cache."""
    global _cached
    cfg_path = path or _CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    safe_write_text(cfg_path, yaml.dump(cfg.model_dump(), allow_unicode=True, sort_keys=False))
    _cached = cfg


def get_model() -> str:
    """Shortcut: return the configured model name."""
    return load_config().model
