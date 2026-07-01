"""
MIB CLI — entry point for `mib` command.
"""
import json
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from mib.core.engine import MIB
from mib.core.models import MemoryEntry, MemoryType
from mib.utils.atomic import safe_write_text

console = Console()


def _build_llm_client():
    """
    Auto-initialize an LLM client from ~/.mib/config.yaml or environment variables.

    Priority order:
      1. ~/.mib/config.yaml provider field
      2. Bedrock env vars  — AWS_BEARER_TOKEN_BEDROCK + ANTHROPIC_BEDROCK_BASE_URL
      3. Standard Anthropic API — ANTHROPIC_API_KEY
      4. None (local-only mode)

    The `anthropic` package is an *optional* dependency — if it isn't installed,
    cloud providers degrade to "local-only" with a hint on how to enable them.
    """
    import os
    from mib.config import load_config

    cfg = load_config()

    # Ollama — fully local, no cloud, no extra deps
    if cfg.provider == "ollama":
        from mib.providers.ollama import OllamaClient
        return OllamaClient(base_url=cfg.ollama_url, model=cfg.ollama_model)

    try:
        import anthropic  # noqa: F401
    except ImportError:
        # Only warn once and only if the user asked for a cloud provider
        wants_cloud = (
            cfg.provider in ("anthropic", "bedrock")
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        )
        if wants_cloud:
            console.print(
                "[yellow]MIB cloud provider requested but the `anthropic` "
                "package is not installed.[/yellow]\n"
                "[dim]Install it with: pip install 'mib-neuralyzer[anthropic]'  "
                "(or [ollama] for fully local mode)[/dim]"
            )
        return None

    import anthropic

    # Bedrock-compatible gateway (custom base URL + bearer token)
    bedrock_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    bedrock_base  = os.environ.get("ANTHROPIC_BEDROCK_BASE_URL") or cfg.base_url
    if bedrock_token and bedrock_base:
        try:
            return anthropic.Anthropic(api_key=bedrock_token, base_url=bedrock_base)
        except Exception:
            return None

    # Standard Anthropic API
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        return anthropic.Anthropic(api_key=api_key)
    except Exception:
        return None


def _get_mib(agent: str = "user") -> MIB:
    return MIB(agent=agent, llm_client=_build_llm_client())


@click.group()
@click.version_option(package_name="mib-neuralyzer")
def main():
    """MIB — Memory curation and identity inference for AI agents."""


# ── config ────────────────────────────────────────────────────────────────────

@main.group("config")
def config_group():
    """Read and write MIB configuration (~/.mib/config.yaml)."""


@config_group.command("get")
@click.argument("key")
def config_get(key: str):
    """Get a config value. Example: mib config get model"""
    from mib.config import load_config
    cfg = load_config()
    val = cfg.model_dump().get(key)
    if val is None:
        console.print(f"[red]Unknown key: {key}[/red]")
        raise SystemExit(1)
    console.print(str(val))


@config_group.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str):
    """Set a config value. Example: mib config set model claude-haiku-4-5-20251001"""
    from mib.config import load_config, save_config, reload_config, MibConfig
    cfg = load_config()
    data = cfg.model_dump()
    if key not in data:
        console.print(f"[red]Unknown key: {key}[/red]")
        console.print(f"[dim]Valid keys: {', '.join(data)}[/dim]")
        raise SystemExit(1)
    data[key] = value
    new_cfg = MibConfig(**data)
    save_config(new_cfg)
    reload_config()
    console.print(f"[green]✓[/green] {key} = {value}")


@config_group.command("path")
def config_path():
    """Show the config file path."""
    from mib.config import _CONFIG_PATH
    console.print(str(_CONFIG_PATH))
    if _CONFIG_PATH.exists():
        console.print(f"[dim]{_CONFIG_PATH.read_text(encoding='utf-8')}[/dim]")
    else:
        console.print("[dim]File does not exist yet — defaults are used.[/dim]")


# ── setup ─────────────────────────────────────────────────────────────────────

@main.command()
def setup():
    """First-run setup: initialize DNA, configure API key, install hooks."""
    import os
    from mib.utils.banner import print_banner
    print_banner()

    console.print("\n[bold]MIB Setup[/bold]")
    console.print("[dim]All data stays local on this machine. No telemetry, no remote storage.[/dim]\n")

    # ── Step 1: initialize DNA store ─────────────────────────────────────────
    # The default profile is always "user" — shared across Claude Code, Copilot,
    # and any other AI tool. Custom agent profiles (for autonomous agents with
    # separate DNA) can be created later with: mib init --agent <name>
    agent = "user"
    base = Path.home() / ".mib" / "agents" / agent
    base.mkdir(parents=True, exist_ok=True)
    for subdir in ["archive", "telemetry"]:
        (base / subdir).mkdir(exist_ok=True)
    shared = Path.home() / ".mib" / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    console.print(f"[green]✓[/green] DNA initialized at [dim]{base}[/dim]")

    # ── Step 2: LLM provider ──────────────────────────────────────────────────
    console.print("\n[bold]LLM provider[/bold]")
    console.print(
        "[dim]MIB uses an LLM for event extraction, privacy filtering, and semantic recall.\n"
        "Without LLM features, MIB runs in local-only mode\n"
        "(decay, conflict detection, Neuralyzation all work).[/dim]"
    )

    console.print(
        "[dim]  anthropic — direct Anthropic API (api.anthropic.com)\n"
        "  ollama    — local Ollama instance (fully private, no data leaves your machine)\n"
        "  skip      — local-only mode, no LLM[/dim]"
    )
    console.print("[dim]  Corporate/Bedrock gateway? Run: mib config set provider bedrock-gateway[/dim]\n")
    provider = click.prompt(
        "Which AI provider are you using?",
        type=click.Choice(["anthropic", "ollama", "skip"], case_sensitive=False),
        default="skip",
    )

    llm_configured = False

    if provider == "anthropic":
        existing_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if existing_key:
            console.print("[green]✓[/green] ANTHROPIC_API_KEY already set in environment.")
            llm_configured = True
        else:
            api_key = click.prompt(
                "Anthropic API key (from console.anthropic.com)",
                default="",
                hide_input=True,
            )
            if api_key:
                _write_api_key_to_profile(api_key)
                console.print("[green]✓[/green] API key saved to shell profile.")
                llm_configured = True
            else:
                console.print("[yellow]![/yellow] No key provided — falling back to local-only mode.")

    elif provider == "ollama":
        from mib.providers.ollama import OllamaClient
        from mib.config import MibConfig, save_config, reload_config
        ollama_url   = click.prompt("Ollama base URL", default="http://localhost:11434")
        ollama_model = click.prompt("Ollama model", default="llama3.1:8b")
        client = OllamaClient(base_url=ollama_url, model=ollama_model)
        if client.is_available():
            console.print(f"[green]✓[/green] Ollama reachable at {ollama_url}")
        else:
            console.print(f"[yellow]![/yellow] Ollama not reachable at {ollama_url} — continuing anyway.")
        cfg = MibConfig(provider="ollama", ollama_url=ollama_url, ollama_model=ollama_model, model=ollama_model)
        save_config(cfg)
        reload_config()
        llm_configured = True

    else:
        console.print("[yellow]![/yellow] Running in local-only mode. Run [bold]mib setup[/bold] again to configure an LLM provider later.")

    # ── Step 3: auto-detect editors and install hooks ────────────────────────
    has_claude_global  = (Path.home() / ".claude").exists()
    has_copilot_global = (Path.home() / ".copilot").exists()

    console.print("\n[bold]Hook installation[/bold]")

    hooks_installed: list[str] = []

    if has_claude_global:
        console.print("[dim]  Claude Code detected — installing hooks automatically...[/dim]")
        _install_claude_code(agent)
        hooks_installed.append("Claude Code")
        # O1-T2: install status bar automatically when Claude Code is detected
        _auto_install_statusbar(agent, editor="claude")
    else:
        if click.confirm("Install Claude Code hooks in this directory?", default=False):
            _install_claude_code(agent)
            hooks_installed.append("Claude Code")
            _auto_install_statusbar(agent, editor="claude")

    if has_copilot_global:
        console.print("[dim]  GitHub Copilot detected — installing hooks automatically...[/dim]")
        _install_copilot(agent)
        hooks_installed.append("GitHub Copilot")
    else:
        if click.confirm("Install GitHub Copilot context file in this directory?", default=False):
            _install_copilot(agent)
            hooks_installed.append("GitHub Copilot")

    # ── Step 4: PATH check (Windows only) ────────────────────────────────────
    import platform
    import shutil
    if platform.system() == "Windows" and not shutil.which("mib"):
        import sys
        scripts_dir = Path(sys.executable).parent / "Scripts"
        console.print("\n[yellow bold]PATH notice[/yellow bold]")
        console.print(
            f"[yellow]The [bold]mib[/bold] command is installed at:[/yellow]\n"
            f"  [dim]{scripts_dir}[/dim]\n"
            "[yellow]but that directory is not on your PATH yet.\n"
            "To fix it permanently, run this in PowerShell:[/yellow]\n\n"
            f'  [bold]$env:PATH += ";{scripts_dir}"[/bold]  [dim]# current session[/dim]\n\n'
            "  Or add it permanently via System Properties → Environment Variables.\n\n"
            "  Alternatively, use [bold]python -m mib[/bold] as a fallback anytime."
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    hooks_display = "  |  ".join(
        f"[green]{h} ✓[/green]" for h in hooks_installed
    ) or "[yellow]none (run mib install --hook claude-code)[/yellow]"

    console.print("\n[bold green]✓ MIB is active[/bold green]")
    console.print(
        f"  DNA:      [dim]{base}[/dim]\n"
        f"  Hooks:    {hooks_display}\n"
        f"  Provider: [dim]{'enabled (' + provider + ')' if llm_configured else 'local-only  (run mib config set provider anthropic to enable LLM)'}[/dim]\n"
    )

    # O3-T2: run doctor automatically so user sees issues immediately
    from mib.doctor.checks import run_all as _run_all
    console.print("[dim]Running self-check...[/dim]")
    _results = _run_all(agent=agent, llm_client=None)
    _table = Table(show_header=True, header_style="bold")
    _table.add_column("Check", width=28)
    _table.add_column("Status", width=6)
    _table.add_column("Detail")
    _status_colors = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
    for _r in _results:
        _color = _status_colors.get(_r["status"], "white")
        _table.add_row(_r["name"], f"[{_color}]{_r['status']}[/{_color}]", _r["detail"])
    console.print(_table)


def _build_transcript_from_jsonl(session_id: str, cwd: str) -> str:
    """Thin wrapper around `mib.commands.transcript.build_transcript_from_jsonl`."""
    from mib.commands.transcript import build_transcript_from_jsonl
    return build_transcript_from_jsonl(session_id, cwd)


def _write_api_key_to_profile(api_key: str) -> None:
    """Best-effort: append ANTHROPIC_API_KEY export to shell profile."""

    line    = f'\nexport ANTHROPIC_API_KEY="{api_key}"\n'
    line_ps = f'\n$env:ANTHROPIC_API_KEY = "{api_key}"\n'
    _append_to_shell_profile(line, line_ps, hint=f'$env:ANTHROPIC_API_KEY = "{api_key[:8]}..."')


def _append_to_shell_profile(line_unix: str, line_ps: str, hint: str) -> None:
    """Write environment variable lines to the appropriate shell profile."""
    import platform

    if platform.system() == "Windows":
        ps_profile = Path.home() / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1"
        try:
            ps_profile.parent.mkdir(parents=True, exist_ok=True)
            with open(ps_profile, "a", encoding="utf-8") as f:
                f.write(line_ps)
            console.print(f"[dim]  Appended to {ps_profile}[/dim]")
            console.print("[dim]  Restart your terminal or run: . $PROFILE[/dim]")
        except Exception:
            console.print("[yellow]  Could not write to profile. Set manually:[/yellow]")
            console.print(f"  [dim]{hint}[/dim]")
    else:
        candidates = [
            Path.home() / ".zshrc",
            Path.home() / ".bashrc",
            Path.home() / ".bash_profile",
        ]
        target = next((p for p in candidates if p.exists()), candidates[0])
        try:
            with open(target, "a", encoding="utf-8") as f:
                f.write(line_unix)
            console.print(f"[dim]  Appended to {target}[/dim]")
            console.print(f"[dim]  Restart your terminal or run: source {target}[/dim]")
        except Exception:
            console.print("[yellow]  Could not write to profile. Set manually:[/yellow]")
            console.print(f"  [dim]{hint}[/dim]")


# ── help ─────────────────────────────────────────────────────────────────────

@main.command("help")
def help_cmd():
    """Show all available commands with descriptions."""
    console.print("\n[bold]MIB — Man In Black · Neuralyzer[/bold]")
    console.print("[dim]Memory curation and identity inference for AI agents.[/dim]\n")

    sections = [
        ("Setup", [
            ("mib setup",                   "First-run wizard: DNA init, provider config, hook install"),
            ("mib init [--agent NAME]",      "Initialize DNA for an agent without the full wizard"),
            ("mib install --hook claude-code|copilot", "Install session hooks into Claude Code or Copilot"),
            ("mib set-statusbar [--editor auto|claude|copilot]", "Wire MIB status bar into your editor"),
        ]),
        ("GitHub Copilot", [
            ("mib copilot-sync [--agent NAME]",              "End-of-session sync: run pipeline + rewrite copilot-instructions.md"),
            ("mib copilot-sync --transcript TEXT",           "Same, with transcript for event extraction and learning"),
            ("cat session.txt | mib copilot-sync",          "Same, piping transcript from a file"),
        ]),
        ("Daily use", [
            ("mib status [--agent NAME]",    "Memory health score, coherence score, trigger state"),
            ("mib diff [--agent NAME]",      "What changed in the DNA since the last session"),
            ("mib genome [--agent NAME]",    "Compact snapshot of the full active DNA"),
            ("mib why ENTRY_ID [--agent NAME]", "Provenance and reinforcement history for one entry"),
        ]),
        ("Neuralyzation", [
            ("mib neuralyze [--agent NAME]",          "Run the Neuralyzer (archive, promote, consolidate)"),
            ("mib neuralyze --explain [--agent NAME]", "Preview what Neuralyzation would do — no changes applied"),
        ]),
        ("Hooks (called automatically)", [
            ("mib hook session-start --agent NAME", "SessionStart: inject DNA context into the agent"),
            ("mib hook stop --agent NAME",          "Stop: buffer reinforcements (no disk I/O)"),
            ("mib hook session-end --agent NAME",   "SessionEnd: full pipeline — decay, promote, learn"),
        ]),
        ("Fork / merge", [
            ("mib fork NAME [--agent SRC]",              "Fork an agent's DNA into a new named profile"),
            ("mib merge NAME [--agent TARGET]",           "3-way merge fork back into parent agent"),
            ("mib delete NAME",                           "Snapshot and delete a fork"),
        ]),
        ("Advanced", [
            ("mib serve [--agent NAME]",       "Start MIB as an MCP server — Claude calls tools in-session (requires mib[mcp])"),
            ("mib status-line [--agent NAME]", "Emit a single status line for custom status bar scripts"),
        ]),
    ]

    for title, commands in sections:
        console.print(f"[bold cyan]{title}[/bold cyan]")
        for cmd, desc in commands:
            console.print(f"  [green]{cmd:<52}[/green] {desc}")
        console.print()

    console.print("[dim]All commands accept --help for full option details, e.g. [bold]mib setup --help[/bold][/dim]\n")


# ── init ─────────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user", help="Profile name (default: user)")
def init(agent: str):
    """Initialize MIB DNA store for a profile.

    The default profile [bold]user[/bold] is shared across all AI tools (Claude Code,
    Copilot, etc.) — this is the recommended setup for personal use.

    Use a custom --agent name only for autonomous agents that need their own
    isolated DNA (e.g. a planner agent, a reviewer agent).
    """
    from mib.utils.banner import print_banner
    print_banner()

    base = Path.home() / ".mib" / "agents" / agent
    base.mkdir(parents=True, exist_ok=True)
    for subdir in ["archive", "telemetry"]:
        (base / subdir).mkdir(exist_ok=True)

    shared = Path.home() / ".mib" / "shared"
    shared.mkdir(parents=True, exist_ok=True)

    if agent == "user":
        console.print(f"[green]✓[/green] MIB initialized — DNA at [dim]{base}[/dim]")
    else:
        console.print(f"[green]✓[/green] MIB initialized for agent [bold]{agent}[/bold] — DNA at [dim]{base}[/dim]")
        console.print("[dim]  Tip: use --agent user for personal DNA shared across all AI tools.[/dim]")


# ── status ────────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
def status(agent: str):
    """Show memory health and trigger score."""
    from mib.utils.banner import print_banner
    print_banner()

    m = _get_mib(agent)
    report = m.status()

    h_color = "green" if report.health_score >= 70 else "yellow" if report.health_score >= 40 else "red"
    c_color = "green" if report.coherence_score >= 70 else "yellow" if report.coherence_score >= 40 else "red"

    import os
    llm_mode = "enabled (Haiku)" if os.environ.get("ANTHROPIC_API_KEY") else "local-only"
    llm_color = "green" if os.environ.get("ANTHROPIC_API_KEY") else "yellow"

    panel_content = (
        f"[{h_color}]Health:    {report.health_score:>3}/100[/{h_color}]\n"
        f"[{c_color}]Coherence: {report.coherence_score:>3}/100[/{c_color}]\n\n"
        f"Active entries:   {report.total_active}\n"
        f"Archived entries: {report.total_archived}\n"
        f"Pending conflicts:{report.pending_conflicts}\n"
        f"Pending petitions:{report.pending_petitions}\n"
        f"Promotions ready: {report.promotions_available}\n\n"
        f"[dim]Trigger score: {report.trigger_score.total:.2f} "
        f"({'FIRES' if report.trigger_score.should_fire else 'below threshold'})[/dim]\n"
        f"[{llm_color}]LLM mode:  {llm_mode}[/{llm_color}]\n"
        f"[dim]DNA path:  {Path.home() / '.mib' / 'agents' / agent}[/dim]"
    )
    console.print(Panel(panel_content, title=f"[bold]MIB Status — {agent}[/bold]", border_style="blue"))


# ── doctor ───────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
@click.option("--clear-errors", "clear_errors_flag", is_flag=True, help="Truncate mib_error.log and exit")
def doctor(agent: str, clear_errors_flag: bool):
    """Run self-checks on MIB installation and DNA health."""
    from mib.doctor.checks import run_all
    from mib.utils.logging import clear_errors

    if clear_errors_flag:
        clear_errors()
        console.print("[green]✓[/green] Error log cleared.")
        return

    llm = _build_llm_client()
    results = run_all(agent=agent, llm_client=llm)

    table = Table(title=f"[bold]MIB Doctor — {agent}[/bold]", show_header=True, header_style="bold")
    table.add_column("Check", width=28)
    table.add_column("Status", width=6)
    table.add_column("Detail")

    status_colors = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
    has_fail = False

    for r in results:
        color = status_colors.get(r["status"], "white")
        table.add_row(r["name"], f"[{color}]{r['status']}[/{color}]", r["detail"])
        if r["status"] == "FAIL":
            has_fail = True

    console.print(table)

    if has_fail:
        console.print("[red]One or more checks FAILED. Review the details above.[/red]")
        raise SystemExit(1)
    else:
        console.print("[green]All checks passed.[/green]")


# ── restore ───────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
@click.option("--date", "snapshot_date", required=True, help="Snapshot date to restore (YYYY-MM-DD)")
def restore(agent: str, snapshot_date: str):
    """Restore DNA from a weekly snapshot. Current state is backed up first."""
    import tarfile as _tarfile
    from mib.utils.snapshot import _snapshots_dir

    snap_path = _snapshots_dir() / f"{snapshot_date}.tar.gz"
    if not snap_path.exists():
        available = sorted(_snapshots_dir().glob("*.tar.gz"))
        avail_list = ", ".join(f.stem for f in available) if available else "none"
        console.print(f"[red]Snapshot not found: {snap_path}[/red]")
        console.print(f"[dim]Available: {avail_list}[/dim]")
        raise SystemExit(1)

    agent_dir = Path.home() / ".mib" / "agents" / agent
    if not click.confirm(
        f"Restore agent '{agent}' from snapshot {snapshot_date}? Current state will be backed up.",
        default=False,
    ):
        console.print("[yellow]Aborted.[/yellow]")
        return

    # Back up current state before overwriting
    from mib.utils.snapshot import create_snapshot
    backup = create_snapshot(agent_dir)
    if backup:
        console.print(f"[dim]Current state backed up to {backup}[/dim]")

    # Extract snapshot — use the `data` filter (Python 3.12+) to block
    # path-traversal and absolute paths in the archive. Falls back to a
    # manual prefix check on older interpreters.
    target_root = agent_dir.parent.resolve()
    with _tarfile.open(snap_path, "r:gz") as tar:
        try:
            tar.extractall(agent_dir.parent, filter="data")
        except TypeError:
            # Python < 3.12: validate members manually
            safe_members = []
            for m in tar.getmembers():
                resolved = (target_root / m.name).resolve()
                if not str(resolved).startswith(str(target_root)):
                    raise RuntimeError(f"Refusing unsafe path in snapshot: {m.name}")
                safe_members.append(m)
            tar.extractall(agent_dir.parent, members=safe_members)  # nosec B202
    console.print(f"[green]✓[/green] Restored from {snap_path}")


# ── neuralyze ─────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
@click.option("--explain", is_flag=True, help="Preview without applying changes")
def neuralyze(agent: str, explain: bool):
    """Run the Neuralyzer. Use --explain for a dry-run preview."""
    m = _get_mib(agent)
    result = m.neuralyze(dry_run=explain)

    if explain:
        console.print(Panel(_format_neuralyze_preview(result),
                            title="[bold]Neuralyzation Preview[/bold]",
                            border_style="yellow"))
        console.print("[dim]No changes applied. Run without --explain to proceed.[/dim]")
    else:
        console.print(Panel(_format_neuralyze_preview(result),
                            title="[bold]Neuralyzation Complete[/bold]",
                            border_style="green"))
        _write_last_report(agent, m.health.compute())


def _format_neuralyze_preview(result: dict) -> str:
    """Thin wrapper around `mib.commands.preview.format_neuralyze_preview`."""
    from mib.commands.preview import format_neuralyze_preview
    return format_neuralyze_preview(result)


# ── add ───────────────────────────────────────────────────────────────────────

@main.command()
@click.argument("content")
@click.option("--type", "mem_type", default="knowledge",
              type=click.Choice([t.value for t in MemoryType], case_sensitive=False),
              help="Memory type (default: knowledge)")
@click.option("--confidence", default=0.80, type=float, show_default=True,
              help="Initial confidence 0.0–1.0")
@click.option("--protected", is_flag=True, default=False,
              help="Protect entry from archival")
@click.option("--agent", default="user")
def add(content: str, mem_type: str, confidence: float, protected: bool, agent: str):
    """Manually add a memory entry to the DNA store.

    \b
    Examples:
      mib add "user prefers no emojis in responses"
      mib add "project uses Spring Boot 3.5" --type knowledge
      mib add "Senior Java developer" --type identity --confidence 0.92 --protected
    """
    import uuid
    from datetime import date as _date

    m_type = MemoryType(mem_type)
    entry = MemoryEntry(
        id=f"{mem_type[:3]}-{uuid.uuid4().hex[:6]}",
        type=m_type,
        content=content,
        confidence=max(0.0, min(1.0, confidence)),
        created_at=_date.today(),
        last_reinforced=_date.today(),
        protected=protected,
        protected_by="user" if protected else None,
        protected_since=_date.today() if protected else None,
        protected_reason="manually added with --protected" if protected else None,
    )

    m = _get_mib(agent)
    entries = m.store.by_type(m_type)
    entries.append(entry)
    m.store.save_entries(m_type, entries)

    lock_icon = " 🔒" if protected else ""
    console.print(f"[green]✓[/green] [{mem_type}] {entry.id}{lock_icon}  {content!r}")


# ── diff ──────────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
def diff(agent: str):
    """Show what changed in the DNA since the last session."""
    m = _get_mib(agent)
    d = m.diff()

    table = Table(title=f"MIB diff — {agent}", show_header=True, header_style="bold")
    table.add_column("Action", style="cyan", width=12)
    table.add_column("ID", width=10)
    table.add_column("Type", width=12)
    table.add_column("Content")

    icons = {
        "promoted": "↑",
        "archived": "⊘",
        "new": "⊕",
        "conflict": "⚑",
        "reinforced": "●",
        "protected": "🔒",
    }
    for action, entries in d.items():
        for e in entries:
            icon = icons.get(action, " ")
            table.add_row(
                f"{icon} {action}",
                e.get("id", ""),
                e.get("type", ""),
                e.get("content", "")[:80],
            )

    console.print(table)
    if "health_delta" in d:
        console.print(f"\nHealth: {d['health_before']} -> {d['health_after']}  "
                      f"Coherence: {d['coherence_before']} -> {d['coherence_after']}")


# ── why ───────────────────────────────────────────────────────────────────────

@main.command()
@click.argument("entry_id")
@click.option("--agent", default="user")
def why(entry_id: str, agent: str):
    """Show provenance and history for a memory entry."""
    m = _get_mib(agent)
    info = m.why(entry_id)
    if not info:
        console.print(f"[red]Entry {entry_id} not found.[/red]")
        return
    rprint(info)


# ── genome ────────────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
def genome(agent: str):
    """Print a compact snapshot of the active DNA."""
    m = _get_mib(agent)
    snapshot = m.genome()
    console.print(Panel(snapshot, title=f"[bold]MIB Genome — {agent}[/bold]", border_style="magenta"))


# ── hook helpers ─────────────────────────────────────────────────────────────

def _log_hook_error(hook_name: str, agent: str, exc: Exception) -> None:
    from mib.utils.logging import log_error
    log_error(hook_name, agent, exc)


def _write_last_report(agent: str, report=None, error: Optional[str] = None) -> None:
    """Persist last-known scores so the status bar can read them.

    On pipeline failure call with ``report=None, error="<message>"`` — the
    status bar will surface a warning flag instead of stale scores.
    """
    import json as _json
    from datetime import datetime

    report_path = Path.home() / ".mib" / "agents" / agent / "last_report.json"
    try:
        if report is not None:
            data = {
                "health_score": report.health_score,
                "coherence_score": report.coherence_score,
                "pending_conflicts": report.pending_conflicts,
                "promotions_available": report.promotions_available,
                "pipeline_error": False,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        else:
            # Preserve the previous scores when possible — only flip the flag
            previous: dict = {}
            if report_path.exists():
                try:
                    previous = _json.loads(report_path.read_text(encoding="utf-8"))
                except Exception:
                    previous = {}
            data = {
                **previous,
                "pipeline_error": True,
                "pipeline_error_message": (error or "")[:300],
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        safe_write_text(report_path, _json.dumps(data))
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("cli:write_last_report", agent, exc)


# ── hook ─────────────────────────────────────────────────────────────────────

@main.group()
def hook():
    """Hook commands called by Claude Code / Copilot integration."""


@hook.command("session-start")
@click.option("--agent", default="user")
@click.option("--topic", default=None)
def hook_session_start(agent: str, topic: Optional[str]):
    """SessionStart hook — outputs DNA context to stdout."""
    try:
        from mib.utils.banner import print_tagline
        print_tagline(stderr=True)

        m = _get_mib(agent)
        context = m.session_start(topic=topic)
        output = {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context,
            }
        }
        print(json.dumps(output))
    except Exception as exc:
        _log_hook_error("session-start", agent, exc)
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": ""}}))


@hook.command("stop")
@click.option("--agent", default="user")
@click.option("--ids", default="", help="Comma-separated referenced entry IDs")
def hook_stop(agent: str, ids: str):
    """Stop hook — buffers reinforcements (async, no output)."""
    referenced = [i.strip() for i in ids.split(",") if i.strip()]
    m = _get_mib(agent)
    m.stop(referenced)


@hook.command("session-end")
@click.option("--agent", default="user")
@click.option("--transcript", default="", help="Session transcript for mib learn")
def hook_session_end(agent: str, transcript: str):
    """SessionEnd hook — runs full pipeline."""
    try:
        # Auto-build transcript from the Claude Code session JSONL when not
        # passed explicitly — Claude Code pipes a JSON payload with sessionId
        # and cwd via stdin, which lets us locate the right JSONL file.
        if not transcript:
            from mib.hooks.claude_code import read_hook_payload
            payload = read_hook_payload()
            session_id = payload.get("session_id") or payload.get("sessionId", "")
            cwd        = payload.get("cwd", "")
            transcript = _build_transcript_from_jsonl(session_id, cwd)

        m = _get_mib(agent)
        report = m.session_end(events=[], session_transcript=transcript)

        # Auto-refresh Copilot instructions if the file already exists
        instructions_path = Path.cwd() / ".github" / "copilot-instructions.md"
        if instructions_path.exists():
            context = m.inject_context()
            safe_write_text(
                instructions_path,
                f"<!-- MIB DNA — auto-updated by mib hook session-end -->\n{context}\n",
            )

        # Write last known scores for status-line polling
        _write_last_report(agent, report)

        try:
            Console(stderr=True).print(
                f"[dim]MIB  H:{report.health_score}  C:{report.coherence_score}[/dim]"
            )
        except OSError:
            # Legacy Windows console can fail Rich's styled write ([Errno 22]
            # Invalid argument). Fall back to a plain stderr print so the
            # session-end hook never crashes just to render the status line.
            sys.stderr.write(
                f"MIB  H:{report.health_score}  C:{report.coherence_score}\n"
            )
    except Exception as exc:
        _log_hook_error("session-end", agent, exc)
        # Surface the failure to the status bar so the user sees something
        # changed — instead of silently leaving stale scores in place.
        try:
            _write_last_report(agent, report=None, error=f"{type(exc).__name__}: {exc}")
        except Exception:
            pass


# ── status-line ──────────────────────────────────────────────────────────────

@main.command("status-line")
@click.option("--agent", default="user")
def status_line(agent: str):
    """Emit a single-line status for the Claude Code status bar."""
    import os
    try:
        m = _get_mib(agent)
        report = m.status()
        h = report.health_score
        c = report.coherence_score
        h_color = "\033[32m" if h >= 70 else "\033[33m" if h >= 40 else "\033[31m"
        c_color = "\033[32m" if c >= 70 else "\033[33m" if c >= 40 else "\033[31m"
        reset = "\033[0m"

        warns = []
        if report.pending_conflicts > 0:
            warns.append(f"⚑{report.pending_conflicts}")
        if report.promotions_available > 0:
            warns.append(f"↑{report.promotions_available}")
        warn_str = (" " + " ".join(warns)) if warns else ""

        llm = "" if os.environ.get("ANTHROPIC_API_KEY") else " [local]"
        import sys
        line = f"MIB {h_color}H:{h}{reset} {c_color}C:{c}{reset}{warn_str}{llm}"
        sys.stdout.buffer.write((line + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    except Exception as exc:
        from mib.utils.logging import log_error
        log_error("status-line", agent, exc)
        print("MIB \033[31m?\033[0m", flush=True)


# ── set-statusbar ────────────────────────────────────────────────────────────

_STATUSBAR_PS1 = '''\
# MIB status bar — auto-generated by `mib set-statusbar`
# Shows: MIB H:XX C:XX | ctx[bar XX%]  +  ⚠ err if errors in last 1h
$ErrorActionPreference = 'SilentlyContinue'

function Read-Stdin {
    try {
        if ([Console]::IsInputRedirected) {
            $raw = [Console]::In.ReadToEnd()
            if ($raw.Trim()) { return $raw | ConvertFrom-Json }
        }
    } catch {}
    return $null
}

function Get-CtxPart($payload) {
    if (-not $payload) { return '' }
    $pct = $payload.context_window?.used_percentage
    if ($null -eq $pct) { return '' }
    $u      = [Math]::Floor([double]$pct)
    $filled = [Math]::Round($u * 10 / 100)
    $bar    = '#' * $filled + '-' * (10 - $filled)
    $color  = if ($u -ge 80) { "`e[31m" } elseif ($u -ge 60) { "`e[33m" } else { "`e[32m" }
    return " | ${color}ctx[$bar $u%]`e[0m"
}

function Get-MibPart {
    $reportPath = Join-Path $HOME ".mib" "agents" "MIB_AGENT" "last_report.json"
    $errorLog   = Join-Path $HOME ".mib" "mib_error.log"

    $errFlag = ''
    if (Test-Path $errorLog) {
        $age = (Get-Date) - (Get-Item $errorLog).LastWriteTime
        if ($age.TotalHours -lt 1) { $errFlag = " `e[31m⚠ err`e[0m" }
    }

    if (-not (Test-Path $reportPath)) { return "MIB `e[33m--`e[0m${errFlag}" }

    try {
        $r     = Get-Content $reportPath -Raw | ConvertFrom-Json
        $h     = [int]$r.health_score
        $c     = [int]$r.coherence_score
        $hc    = if ($h -ge 70) { "`e[32m" } elseif ($h -ge 40) { "`e[33m" } else { "`e[31m" }
        $cc    = if ($c -ge 70) { "`e[32m" } elseif ($c -ge 40) { "`e[33m" } else { "`e[31m" }
        $reset = "`e[0m"
        return "MIB ${hc}H:${h}${reset} ${cc}C:${c}${reset}${errFlag}"
    } catch {
        return "MIB `e[31m?`e[0m${errFlag}"
    }
}

$payload = Read-Stdin
$mib     = Get-MibPart
$ctx     = Get-CtxPart $payload
[Console]::Write("${mib}${ctx}`n")
'''

_STATUSBAR_SH = '''\
#!/usr/bin/env bash
# MIB status bar — auto-generated by `mib set-statusbar`
REPORT="$HOME/.mib/agents/MIB_AGENT/last_report.json"
ERROR_LOG="$HOME/.mib/mib_error.log"

err_flag=""
if [ -f "$ERROR_LOG" ]; then
    age=$(( $(date +%s) - $(date -r "$ERROR_LOG" +%s 2>/dev/null || echo 0) ))
    [ "$age" -lt 3600 ] && err_flag=" \\033[31m⚠ err\\033[0m"
fi

if [ ! -f "$REPORT" ]; then
    printf "MIB \\033[33m--\\033[0m%s\\n" "$err_flag"
    exit 0
fi

h=$(python3 -c "import json,sys; d=json.load(open('$REPORT')); print(d['health_score'])" 2>/dev/null)
c=$(python3 -c "import json,sys; d=json.load(open('$REPORT')); print(d['coherence_score'])" 2>/dev/null)

color() { local v=$1; if [ "$v" -ge 70 ]; then echo "\\033[32m"; elif [ "$v" -ge 40 ]; then echo "\\033[33m"; else echo "\\033[31m"; fi; }
R="\\033[0m"

printf "MIB $(color $h)H:%s$R $(color $c)C:%s$R%s\\n" "$h" "$c" "$err_flag"
'''


@main.command("set-statusbar")
@click.option("--agent", default="user", help="Profile name to track (default: user)")
@click.option(
    "--editor",
    type=click.Choice(["claude", "copilot", "auto"], case_sensitive=False),
    default="auto",
    help="Target editor (auto detects from filesystem).",
)
def set_statusbar(agent: str, editor: str):
    """Install the MIB status bar into your editor settings.

    Generates a platform-appropriate script in ~/.mib/scripts/ and
    wires it into the editor settings as the statusLine command.
    Shows: MIB H:XX C:XX | context window usage. Nothing else.

    Supports Claude Code (~/.claude/settings.json) and
    GitHub Copilot (~/.copilot/settings.json or VS Code settings).
    """
    import platform

    scripts_dir = Path.home() / ".mib" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    is_windows = platform.system() == "Windows"
    if is_windows:
        script_path = scripts_dir / "statusbar.ps1"
        content = _STATUSBAR_PS1.replace("MIB_AGENT", agent)
        command = f"pwsh -NoProfile -NonInteractive -File {script_path}"
    else:
        script_path = scripts_dir / "statusbar.sh"
        content = _STATUSBAR_SH.replace("MIB_AGENT", agent)
        command = str(script_path)

    script_path.write_text(content, encoding="utf-8")
    if not is_windows:
        script_path.chmod(0o755)
    console.print(f"[green]✓[/green] Script written to [dim]{script_path}[/dim]")

    # Detect editor if auto
    resolved = editor
    if editor == "auto":
        if (Path.home() / ".claude").exists():
            resolved = "claude"
        elif (Path.home() / ".copilot").exists():
            resolved = "copilot"
        else:
            console.print(
                "[yellow]![/yellow] Could not auto-detect editor. "
                "Use [bold]--editor claude[/bold] or [bold]--editor copilot[/bold]."
            )
            console.print(f"[dim]Script is ready at {script_path} — wire it manually.[/dim]")
            return

    if resolved == "claude":
        settings_path = Path.home() / ".claude" / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if settings_path.exists():
            try:
                existing = json.loads(settings_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        existing["statusLine"] = {"type": "command", "command": command, "refreshInterval": 60}
        safe_write_text(settings_path, json.dumps(existing, indent=2))
        console.print(f"[green]✓[/green] statusLine set in [dim]{settings_path}[/dim]")

    elif resolved == "copilot":
        # GitHub Copilot does not have a native statusLine hook — write to
        # copilot-instructions.md so the context is injected at chat start.
        instructions_path = Path.cwd() / ".github" / "copilot-instructions.md"
        instructions_path.parent.mkdir(parents=True, exist_ok=True)
        m = _get_mib(agent)
        ctx = m.inject_context()
        safe_write_text(
            instructions_path,
            f"<!-- MIB DNA — run `mib set-statusbar` to refresh -->\n{ctx}\n",
        )
        console.print(f"[green]✓[/green] Copilot context written to [dim]{instructions_path}[/dim]")
        console.print(
            "[dim]Note: GitHub Copilot has no status bar API — "
            "MIB context is injected via copilot-instructions.md instead.[/dim]"
        )

    console.print("[dim]Status bar shows: MIB H:XX C:XX | ctx[bar XX%][/dim]")
    console.print("[dim]Restart your editor to apply.[/dim]")


# ── install ───────────────────────────────────────────────────────────────────

@main.command()
@click.option("--hook", "hook_target", type=click.Choice(["claude-code", "copilot"]), required=True)
@click.option("--agent", default="user")
def install(hook_target: str, agent: str):
    """Install MIB hooks into Claude Code or GitHub Copilot."""
    if hook_target == "claude-code":
        _install_claude_code(agent)
    elif hook_target == "copilot":
        _install_copilot(agent)


def _install_claude_code(agent: str = "user"):
    import shutil
    settings_path = Path.cwd() / ".claude" / "settings.json"
    settings_path.parent.mkdir(exist_ok=True)

    existing = {}
    if settings_path.exists():
        existing = json.loads(settings_path.read_text())

    # Session hooks — omit --agent when using the default "user" profile
    hooks = existing.setdefault("hooks", {})
    start_cmd = "mib hook session-start" if agent == "user" else f"mib hook session-start --agent {agent}"
    end_cmd   = "mib hook session-end"   if agent == "user" else f"mib hook session-end --agent {agent}"
    stop_cmd = "mib hook stop" if agent == "user" else f"mib hook stop --agent {agent}"
    hooks["SessionStart"] = [{"matcher": "", "hooks": [{"type": "command", "command": start_cmd}]}]
    hooks["Stop"]         = [{"matcher": "", "hooks": [{"type": "command", "command": stop_cmd,  "timeout": 8}]}]
    hooks["SessionEnd"]   = [{"matcher": "", "hooks": [{"type": "command", "command": end_cmd,   "timeout": 8}]}]

    # MCP server
    mib_path = shutil.which("mib") or "mib"
    mcp_servers = existing.setdefault("mcpServers", {})
    mcp_entry: dict = {"command": mib_path, "args": ["serve"], "env": {}}
    if agent != "user":
        mcp_entry["args"] = ["serve", "--agent", agent]
    mcp_servers["mib"] = mcp_entry

    safe_write_text(settings_path, json.dumps(existing, indent=2))
    console.print(f"[green]✓[/green] MIB hooks installed in [dim]{settings_path}[/dim]")
    console.print(f"[green]✓[/green] MIB MCP server registered ([dim]{mib_path} serve[/dim])")


def _install_copilot(agent: str):
    settings_path = Path.home() / ".copilot" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if settings_path.exists():
        try:
            existing = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    start_cmd = "mib hook session-start" if agent == "user" else f"mib hook session-start --agent {agent}"
    end_cmd   = "mib hook session-end"   if agent == "user" else f"mib hook session-end --agent {agent}"

    hooks = existing.setdefault("hooks", {})
    hooks["SessionStart"] = [{"type": "command", "command": start_cmd, "timeout": 5}]
    hooks["Stop"]         = [{"type": "command", "command": end_cmd,   "timeout": 8}]

    safe_write_text(settings_path, json.dumps(existing, indent=2))
    console.print(f"[green]✓[/green] MIB hooks installed in [dim]{settings_path}[/dim]")

    # Write the DNA to copilot-instructions.md immediately so the agent has
    # context from the very first session — no manual copilot-sync required.
    instructions_path = Path.cwd() / ".github" / "copilot-instructions.md"
    if instructions_path.parent.exists():
        m = _get_mib(agent)
        ctx = m.inject_context()
        safe_write_text(
            instructions_path,
            f"<!-- MIB DNA — auto-updated by `mib copilot-sync` -->\n{ctx}\n",
        )
        console.print(f"[green]✓[/green] DNA written to [dim]{instructions_path}[/dim]")
    else:
        console.print(
            "[yellow]![/yellow] No [bold].github/[/bold] directory found here.\n"
            "  Run [bold]mib copilot-sync[/bold] from your project root to inject the DNA."
        )



def _auto_install_statusbar(agent: str, editor: str) -> None:
    """Install status bar for the given editor during setup (silent, no prompts)."""
    import platform

    scripts_dir = Path.home() / ".mib" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    is_windows = platform.system() == "Windows"
    if is_windows:
        script_path = scripts_dir / "statusbar.ps1"
        content = _STATUSBAR_PS1.replace("MIB_AGENT", agent)
        command = f"pwsh -NoProfile -NonInteractive -File {script_path}"
    else:
        script_path = scripts_dir / "statusbar.sh"
        content = _STATUSBAR_SH.replace("MIB_AGENT", agent)
        command = str(script_path)

    script_path.write_text(content, encoding="utf-8")
    if not is_windows:
        script_path.chmod(0o755)

    if editor == "claude":
        settings_path = Path.home() / ".claude" / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict = {}
        if settings_path.exists():
            try:
                existing = json.loads(settings_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        existing["statusLine"] = {"type": "command", "command": command, "refreshInterval": 60}
        safe_write_text(settings_path, json.dumps(existing, indent=2))
        console.print(f"[green]✓[/green] Status bar configured in [dim]{settings_path}[/dim]")


# ── copilot-sync ──────────────────────────────────────────────────────────────

@main.command("copilot-sync")
@click.option("--agent", default="user", help="Profile name (default: user)")
@click.option(
    "--transcript", default="", show_default=False,
    help="Paste or pipe the session transcript so MIB can learn from it.",
)
def copilot_sync(agent: str, transcript: str):
    """End-of-session sync for GitHub Copilot users.

    Because Copilot has no session hooks, run this command after each chat to:

    \b
      1. Run the full MIB pipeline on the session transcript (decay, learn, neuralyze)
      2. Rewrite .github/copilot-instructions.md with the updated DNA

    Example — paste transcript inline:

    \b
      mib copilot-sync --transcript "User: ... Assistant: ..."

    Example — pipe from a file:

    \b
      cat session.txt | mib copilot-sync

    If no transcript is provided the pipeline still runs (decay + neuralyzation),
    but no new events are extracted.
    """
    import sys

    # Accept transcript from stdin if nothing was passed via --transcript
    if not transcript and not sys.stdin.isatty():
        transcript = sys.stdin.read()

    m = _get_mib(agent)

    # ── Step 1: run full session-end pipeline ─────────────────────────────────
    console.print("[dim]Running MIB pipeline...[/dim]")
    report = m.session_end(events=[], session_transcript=transcript)

    h_color = "green" if report.health_score >= 70 else "yellow" if report.health_score >= 40 else "red"
    c_color = "green" if report.coherence_score >= 70 else "yellow" if report.coherence_score >= 40 else "red"
    console.print(
        f"[{h_color}]H:{report.health_score}[/{h_color}]  "
        f"[{c_color}]C:{report.coherence_score}[/{c_color}]  "
        f"active:{report.total_active}  conflicts:{report.pending_conflicts}"
    )

    # ── Step 2: rewrite copilot-instructions.md ───────────────────────────────
    instructions_path = Path.cwd() / ".github" / "copilot-instructions.md"
    if not instructions_path.parent.exists():
        console.print(
            "[yellow]![/yellow] No .github/ directory found in the current folder.\n"
            "  Run this command from your project root, or create .github/ first.\n"
            "  Skipping copilot-instructions.md update."
        )
        return

    context = m.inject_context()
    safe_write_text(
        instructions_path,
        f"<!-- MIB DNA — auto-updated by mib copilot-sync -->\n{context}\n",
    )
    console.print(f"[green]✓[/green] DNA synced to [dim]{instructions_path}[/dim]")

    if report.pending_conflicts:
        console.print(f"[yellow]  {report.pending_conflicts} unresolved conflict(s) — run [bold]mib neuralyze[/bold] to resolve.[/yellow]")
    if report.promotions_available:
        console.print(f"[dim]  {report.promotions_available} promotion(s) ready — will apply on next neuralyze.[/dim]")


# ── fork / merge / delete ────────────────────────────────────────────────────

@main.command()
@click.argument("name")
@click.option("--agent", default="user", help="Source agent to fork from (default: user)")
def fork(name: str, agent: str):
    """Fork an agent's DNA into a new named profile.

    \b
    Creates ~/.mib/agents/<name>/ as a deep copy of <agent>.
    An origin.yaml marker records the parent agent and fork date.
    Use `mib merge <name>` to reconcile changes back.

    Example: mib fork project-x
    """
    import shutil

    base_dir = Path.home() / ".mib" / "agents"
    src_dir  = base_dir / agent
    dst_dir  = base_dir / name

    if not src_dir.exists():
        console.print(f"[red]Agent '{agent}' not found at {src_dir}[/red]")
        raise SystemExit(1)
    if dst_dir.exists():
        console.print(f"[red]Fork '{name}' already exists at {dst_dir}[/red]")
        console.print("[dim]Use a different name or run [bold]mib delete[/bold] first.[/dim]")
        raise SystemExit(1)

    shutil.copytree(src_dir, dst_dir)

    # Write origin marker
    from datetime import date
    from mib.utils.atomic import safe_write_text
    import yaml as _yaml
    origin = {
        "parent_agent": agent,
        "forked_at": date.today().isoformat(),
    }
    safe_write_text(dst_dir / "origin.yaml", _yaml.dump(origin))

    # Store a snapshot of the base state for 3-way merge
    origin_snap_dir = dst_dir / "_origin_snapshot"
    shutil.copytree(src_dir, origin_snap_dir)

    console.print(f"[green]✓[/green] Forked [bold]{agent}[/bold] → [bold]{name}[/bold]")
    console.print(f"[dim]  Fork path:   {dst_dir}[/dim]")
    console.print(f"[dim]  Parent:      {agent}[/dim]")
    console.print(f"[dim]  Forked on:   {date.today()}[/dim]")


@main.command()
@click.argument("name")
@click.option("--agent", default="user", help="Target agent to merge into (default: user)")
def merge(name: str, agent: str):
    """Merge a fork's DNA back into the parent agent.

    \b
    Performs a 3-way merge (base, current, fork):
      - New entries in fork are added to current
      - Diverged entries with gap > 0.10 are auto-resolved (higher conf wins)
      - Diverged entries with gap ≤ 0.10 escalate to a MIB Council petition

    Example: mib merge project-x
    """
    base_dir   = Path.home() / ".mib" / "agents"
    fork_dir   = base_dir / name
    target_dir = base_dir / agent

    if not fork_dir.exists():
        console.print(f"[red]Fork '{name}' not found at {fork_dir}[/red]")
        raise SystemExit(1)
    if not target_dir.exists():
        console.print(f"[red]Agent '{agent}' not found at {target_dir}[/red]")
        raise SystemExit(1)

    origin_snap_dir = fork_dir / "_origin_snapshot"
    if not origin_snap_dir.exists():
        console.print(
            f"[yellow]![/yellow] No origin snapshot found in fork '{name}'.\n"
            "[dim]Cannot perform 3-way merge — falling back is unsafe. Aborting.[/dim]"
        )
        raise SystemExit(1)

    target_store = MIB(agent=agent, base_dir=base_dir.parent, llm_client=None).store

    from mib.merge.strategy import merge_fork
    console.print(f"[dim]Merging [bold]{name}[/bold] → [bold]{agent}[/bold]...[/dim]")
    summary = merge_fork(target_store, fork_dir, origin_snap_dir)

    console.print("[green]✓[/green] Merge complete")
    console.print(
        f"  added:        {summary['added']}\n"
        f"  auto-resolved:{summary['auto_resolved']}\n"
        f"  conflicts:    {summary['conflicts']}  (petitions created)"
    )
    if summary["conflicts"]:
        console.print(
            f"[yellow]  {summary['conflicts']} conflict(s) escalated to MIB Council "
            f"— run [bold]mib status[/bold] to review.[/yellow]"
        )


@main.command("delete")
@click.argument("name")
@click.option("--agent", default="user", help="Source agent the fork was created from")
def delete_fork(name: str, agent: str):
    """Delete a fork after snapshotting it.

    \b
    Before deletion, creates a snapshot in ~/.mib/snapshots/ so the fork
    can be recovered if needed.

    Example: mib delete project-x
    """
    import shutil

    base_dir = Path.home() / ".mib" / "agents"
    fork_dir = base_dir / name

    if not fork_dir.exists():
        console.print(f"[red]Fork '{name}' not found at {fork_dir}[/red]")
        raise SystemExit(1)

    if not click.confirm(
        f"Delete fork '{name}'? A snapshot will be saved first.",
        default=False,
    ):
        console.print("[yellow]Aborted.[/yellow]")
        return

    # Snapshot before deletion
    from mib.utils.snapshot import create_snapshot
    snap = create_snapshot(fork_dir)
    if snap:
        console.print(f"[dim]Snapshot saved: {snap}[/dim]")
    else:
        console.print("[yellow]![/yellow] Snapshot failed — proceeding with deletion anyway.")

    shutil.rmtree(fork_dir)
    console.print(f"[green]✓[/green] Fork [bold]{name}[/bold] deleted.")


# ── resolve (MIB Council) ────────────────────────────────────────────────────

@main.command()
@click.argument("petition_id")
@click.argument("outcome", type=click.Choice(["a", "b", "both", "neither"]))
@click.option("--agent", default="user")
def resolve(petition_id: str, outcome: str, agent: str):
    """Resolve a MIB Council petition.

    \b
    PETITION_ID  the pet-XXXXXX id shown in [MIB_COUNCIL] or `mib status`
    OUTCOME      a       → keep first entry, archive second
                 b       → keep second entry, archive first
                 both    → keep both, clear the conflict flag
                 neither → archive both
    """
    m = _get_mib(agent)
    ok = m.store.resolve_petition(petition_id, outcome)
    if ok:
        console.print(f"[green]✓[/green] Petition [bold]{petition_id}[/bold] resolved: {outcome}")
    else:
        console.print(
            f"[red]Petition {petition_id} not found or already resolved.[/red]\n"
            "[dim]Run [bold]mib status[/bold] to see pending petitions.[/dim]"
        )
        raise SystemExit(1)


# ── serve (MCP) ───────────────────────────────────────────────────────────────

@main.command()
@click.option("--agent", default="user")
@click.option("--port", default=None, type=int)
def serve(agent: str, port: Optional[int]):
    """Start MIB as an MCP server."""
    try:
        from mib.mcp_server import run_mcp_server
        run_mcp_server(agent=agent, port=port)
    except ImportError:
        console.print("[red]MCP server requires: pip install mib-neuralyzer[mcp][/red]")
        sys.exit(1)
