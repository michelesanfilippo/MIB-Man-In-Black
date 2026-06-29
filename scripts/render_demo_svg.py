"""
Render a static SVG snapshot of the MIB demo's final state for the README.

Uses Rich's built-in ``Console.save_svg``: vector output, no external tools,
no Node.js, no asciinema. Re-run after demo content changes.

Usage:
    python scripts/render_demo_svg.py
    python scripts/render_demo_svg.py --out docs/custom.svg
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.panel import Panel
from rich.terminal_theme import MONOKAI

import examples.demo_session as demo  # noqa: E402


def render(out_path: Path) -> None:
    """Run only the demo's final-state section into a recording console."""
    # Replace the module-level console so every helper writes to our recorder.
    recorder = Console(record=True, width=108, force_terminal=True)
    demo.console = recorder

    base = Path(tempfile.mkdtemp(prefix="mib-demo-svg-"))
    try:
        # Session 1 — quiet ingest, we don't render its tables
        llm1 = demo.ScriptedLLM(demo.SESSION_1_SCRIPT)
        mib1 = demo.MIB(agent="demo", base_dir=base, llm_client=llm1)
        mib1.session_end(events=[], session_transcript=demo.SESSION_1_TRANSCRIPT)

        # Session 2 — same agent, supersedes the stale facts
        llm2 = demo.ScriptedLLM(demo.SESSION_2_SCRIPT)
        mib2 = demo.MIB(agent="demo", base_dir=base, llm_client=llm2)
        mib2.session_end(events=[], session_transcript=demo.SESSION_2_TRANSCRIPT)

        # Render only the "final state" panel — that's the bit worth showing
        recorder.print(Panel.fit(
            "[bold]MIB demo — final state after 2 sessions[/bold]\n"
            "[dim]Spring Boot 2 / Java 11 superseded by Spring Boot 3 / Java 21[/dim]",
            border_style="cyan",
        ))
        recorder.print()
        demo._print_active(mib2)
        recorder.print()
        demo._print_archive(mib2)
        recorder.print()
        demo._print_health(mib2)
        recorder.print()
        recorder.print(Panel(
            mib2.genome(),
            title="Genome snapshot",
            border_style="magenta",
        ))
    finally:
        shutil.rmtree(base, ignore_errors=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    recorder.save_svg(str(out_path), title="MIB demo", theme=MONOKAI)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "demo.svg",
        help="Output SVG path (default: docs/demo.svg)",
    )
    args = parser.parse_args(argv)
    render(args.out)
    size = args.out.stat().st_size
    print(f"Wrote {args.out} ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
