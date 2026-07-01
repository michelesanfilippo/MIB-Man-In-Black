"""Render a Neuralyzation result dict to human-readable preview text.

Used by `mib neuralyze --explain` and the dry-run path. Pure formatter — no
Click, no Console — so it can be unit-tested with fixture dicts.
"""
from __future__ import annotations

NEURALYZE_ACTION_KEYS = ("archive", "promote", "consolidate", "protect")


def format_neuralyze_preview(result: dict) -> str:
    lines: list[str] = []
    for action in NEURALYZE_ACTION_KEYS:
        entries = result.get(action, [])
        if not entries:
            continue
        lines.append(f"[bold]{action.upper()}  ({len(entries)})[/bold]")
        for e in entries:
            if not isinstance(e, dict):
                continue
            reason = e.get("reason") or e.get("to_type") or ""
            lines.append(
                f"  · {e.get('id','?')}  [{e.get('type','?')}]"
                f"  \"{e.get('content','?')}\"  {reason}"
            )
        lines.append("")

    if "health_delta" in result:
        h_delta = result["health_delta"]
        delta_str = f" ({'+' if h_delta >= 0 else ''}{h_delta})" if h_delta != 0 else ""
        lines.append(
            f"Health: {result['health_before']} -> {result['health_after']}{delta_str}  |  "
            f"Coherence: {result['coherence_before']} -> {result['coherence_after']}"
        )

    return "\n".join(lines) if lines else "Nothing to do."
