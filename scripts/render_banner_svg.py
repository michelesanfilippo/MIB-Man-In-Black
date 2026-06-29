"""
Render the MIB ASCII banner as a coloured vector SVG using Rich's
Console.save_svg. No external tools required.

Usage:
    python scripts/render_banner_svg.py
    python scripts/render_banner_svg.py --out docs/banner.svg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.terminal_theme import MONOKAI


def render(out_path: Path) -> None:
    recorder = Console(record=True, width=78, force_terminal=True)

    # Temporarily redirect the module-level stdout check in _should_suppress
    # by passing stderr=False and ensuring our recorder is a "TTY" from
    # Rich's point of view (force_terminal=True covers that).
    import os
    os.environ["MIB_NO_BANNER"] = "0"  # ensure not suppressed

    # Patch _should_suppress so it never returns True for our recorder
    import mib.utils.banner as banner_mod
    original = banner_mod._should_suppress
    banner_mod._should_suppress = lambda stderr=False: False

    # Replace print target: banner functions accept a Console kwarg via
    # the stderr flag, but they construct their own Console internally.
    # We swap the module-level Console constructor to always return ours.
    original_console_cls = banner_mod.Console

    class _RecordingConsole:
        """Proxy: any Console(stderr=...) call inside banner returns recorder."""
        def __new__(cls, *args, **kwargs):
            return recorder

    banner_mod.Console = _RecordingConsole

    try:
        banner_mod.print_banner(stderr=False)
    finally:
        banner_mod.Console = original_console_cls
        banner_mod._should_suppress = original
        if "MIB_NO_BANNER" in os.environ:
            del os.environ["MIB_NO_BANNER"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    recorder.save_svg(str(out_path), title="MIB — Man In Black", theme=MONOKAI)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "banner.svg",
    )
    args = parser.parse_args(argv)
    render(args.out)
    size = args.out.stat().st_size
    print(f"Wrote {args.out} ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
