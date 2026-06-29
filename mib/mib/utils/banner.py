"""
MIB ASCII banner.

Call `print_banner()` at the start of interactive commands.

Suppression rules:
- ``MIB_NO_BANNER=1`` env var (CI, scripting).
- Auto-suppressed when stdout (or stderr, if ``stderr=True``) is not a TTY,
  so piping ``mib status > log`` won't fill the file with ANSI art.

Colour is applied per-line via Rich styles — no inline markup inside
the art string, so backslashes and special chars are never misread.
"""
from __future__ import annotations
import os
import re
import sys

from rich.color import Color
from rich.console import Console
from rich.style import Style
from rich.text import Text


def _should_suppress(stderr: bool = False) -> bool:
    """Return True if the banner should be skipped for this invocation."""
    if os.environ.get("MIB_NO_BANNER") == "1":
        return True
    stream = sys.stderr if stderr else sys.stdout
    try:
        if not stream.isatty():
            return True
    except (AttributeError, ValueError):
        # Closed or wrapped streams (e.g. in tests) — be conservative, skip.
        return True
    return False

_ART: list[str] = [
    "...............................:++xXXXXx+;:...:............................",
    "...........................:..:+xX$&&&&$X+;:..:............................",
    "..........................:;..;+x$&&&&&&$X+:..;:...........................",
    "..........................;xx;;+X&&&&&&&&Xx;;;+:...........................",
    "...........................&&;:;+X&&&&&&X+;:x&$:...........................",
    ".........................:+:.........::.......+;:..........................",
    ".........................+:$+.....:x&&+......$x;+..........................",
    ".........................:Xx$+xX$$x$&&Xx$XXx+&;X...........................",
    "...........................:$;++X+;;x+;:Xxx++&:............................",
    "............................X++++++;;;;+x+++xX.............................",
    ".............................+;;;;;++++;;;;;+..............................",
    ".............................:+;+++xxx+++;+;:..............................",
    ".............................X::;+xX&$Xx+;:.;..............................",
    "...........................:.&;..:+xxxx;:..:&.:..........................",
    "..........................+:;&&&:..:::....&&&+:;...........................",
    "........................::+:x&&&&&+;+;;:X&&&&;:;::.........................",
    ".......................:.:...&&&&&&$..&&&&&&X...:.:........................",
    ".............................$&&&&+.:..&&&&&+..............................",
    ".........+...................x&&&&&+:x&&&&&&;...................::...........",
]

_TAGLINE = "      ===  M . I . B  ===  active"

_ART_SMALL: list[str] = [
    "..........;xx;;+X&&&&&&&&Xx;;;+:..........",
    "...........&&;:;+X&&&&&&X+;:x&$:..........",
    ".........:+:.........::.......+;:.........",
    ".........................:Xx$+xX$$x$&&Xx$XXx+&;X...",
    ".............+;;;;;++++;;;;;+.............",
    "..........+:;&&&:..:::....&&&+:;..........",
    "........::+:x&&&&&+;+;;:X&&&&;:;::........",
]
_TAGLINE_SMALL = "  === M.I.B active ==="

# Gradient: red (220, 30, 30) → azure (30, 200, 255)
_R0, _G0, _B0 = 220, 30,  30
_R1, _G1, _B1 =  30, 200, 255


def _gradient_style(i: int, total: int) -> Style:
    t = i / max(total - 1, 1)
    r = round(_R0 + (_R1 - _R0) * t)
    g = round(_G0 + (_G1 - _G0) * t)
    b = round(_B0 + (_B1 - _B0) * t)
    return Style(color=Color.from_rgb(r, g, b))


def print_tagline(stderr: bool = False) -> None:
    """Print only the tagline — no art. Used at session-start."""
    if _should_suppress(stderr=stderr):
        return
    try:
        con = Console(stderr=stderr, highlight=False, legacy_windows=False)
        con.print(Text(_TAGLINE, style=_gradient_style(len(_ART), len(_ART) + 1) + Style(bold=True)))
        con.print()
    except Exception:
        print(_TAGLINE, flush=True)
        print()


def print_banner_small(stderr: bool = False) -> None:
    """Compact banner for session-start hook (7 lines + tagline)."""
    if _should_suppress(stderr=stderr):
        return
    total = len(_ART_SMALL) + 1
    try:
        con = Console(stderr=stderr, highlight=False, legacy_windows=False)
        for i, art_line in enumerate(_ART_SMALL):
            con.print(Text(art_line, style=_gradient_style(i, total)))
        con.print(Text(_TAGLINE_SMALL, style=_gradient_style(total - 1, total) + Style(bold=True)))
        con.print()
    except Exception:
        for art_line in _ART_SMALL:
            print(art_line, flush=True)
        print(_TAGLINE_SMALL, flush=True)
        print()


def print_banner(stderr: bool = False) -> None:
    """Print the MIB banner. Pass stderr=True for hook contexts."""
    if _should_suppress(stderr=stderr):
        return
    total = len(_ART) + 1  # +1 for tagline
    try:
        con = Console(stderr=stderr, highlight=False, legacy_windows=False)
        for i, art_line in enumerate(_ART):
            con.print(Text(art_line, style=_gradient_style(i, total)))
        con.print(Text(_TAGLINE, style=_gradient_style(total - 1, total) + Style(bold=True)))
        con.print()
    except Exception:
        for art_line in _ART:
            print(art_line, flush=True)
        print(_TAGLINE, flush=True)
        print()
