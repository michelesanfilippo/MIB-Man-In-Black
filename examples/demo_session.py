"""
MIB demo session — runs the full pipeline on synthetic transcripts in a
temporary directory, with a scripted fake LLM. No API key required.

Run:
    python examples/demo_session.py
    python examples/demo_session.py --keep    # keep the temp dir around
    python examples/demo_session.py --json    # machine-readable summary

What it shows
-------------
1. SessionStart on an empty DNA → bare-bones context injection.
2. SessionEnd on a first transcript → events extracted, DNA populated.
3. SessionStart again → DNA is now injected into the next agent's context.
4. SessionEnd on a SECOND transcript that *supersedes* the first
   (Java 11 -> Java 21, Spring Boot 2 -> Spring Boot 3). MIB detects the
   migration: the old entries go to the archive while the new ones take
   their place.
5. Final genome snapshot, archived entries, and health report.

Every concept the README claims is exercised end-to-end, fully offline,
in a self-contained throwaway directory.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from mib.core.engine import MIB
from mib.core.models import MemoryType


# ─────────────────────────────────────────────────────────────────────────────
# Scripted fake LLM
# ─────────────────────────────────────────────────────────────────────────────
#
# MIB calls the LLM in four passes per session:
#   1. _extract_from_turn   — one call per user turn, returns a JSON array
#   2. _consolidate         — once per session, dedupes the candidates
#   3. _detect_migrations   — once, flags "X -> Y" transitions
#   4. _privacy_filter      — once, marks safe/unsafe
# plus, in engine._auto_reinforce, one call to match active entries.
#
# We route the response based on a marker in the prompt. The marker text is
# stable across MIB releases because it comes from the constants in
# mib.extraction.extractor and mib.core.engine.


class _FakeText:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.content = [_FakeText(text)]


class _FakeMessages:
    def __init__(self, router) -> None:
        self._router = router

    def create(self, *, model: str, max_tokens: int, messages: list[dict], **_) -> _FakeResponse:
        prompt = messages[-1]["content"] if messages else ""
        return _FakeResponse(self._router(prompt))


class ScriptedLLM:
    """Tiny deterministic LLM stand-in. Routes prompts by keyword."""

    def __init__(self, script: dict[str, Any]) -> None:
        self.script = script
        self.messages = _FakeMessages(self._route)
        self._turn_idx = 0

    def reset_turns(self) -> None:
        self._turn_idx = 0

    def _route(self, prompt: str) -> str:
        if "MIB's signal extractor" in prompt:
            return self._handle_extract(prompt)
        if "MIB's consolidation engine" in prompt:
            return _extract_inline_json_array(prompt)
        if "MIB's migration detector" in prompt:
            return json.dumps(self.script.get("migrations", []))
        if "MIB's privacy filter" in prompt:
            ids = _extract_event_ids(prompt)
            return json.dumps([{"event_id": eid, "safe": True} for eid in ids])
        return "[]"

    def _handle_extract(self, prompt: str) -> str:
        turns = self.script.get("extract_turns", [])
        idx = self._turn_idx
        self._turn_idx += 1
        if idx < len(turns):
            return json.dumps(turns[idx])
        return "[]"


def _extract_inline_json_array(prompt: str) -> str:
    m = re.search(r"\[[\s\S]*\]", prompt)
    return m.group(0) if m else "[]"


def _extract_event_ids(prompt: str) -> list[str]:
    return re.findall(r'"event_id"\s*:\s*"([^"]+)"', prompt)


# ─────────────────────────────────────────────────────────────────────────────
# Demo content — fully neutral, no real org or product names
# ─────────────────────────────────────────────────────────────────────────────

SESSION_1_TRANSCRIPT = (
    "User: I'm a backend Java developer. I work on a fleet of microservices, "
    "mostly Spring Boot 2 on Java 11. We deploy to Kubernetes through a CI "
    "pipeline. The team is small so I touch everything from the controller "
    "down to the persistence layer.\n\n"
    "User: I prefer lean controllers that delegate to a service layer. I "
    "really dislike God Classes — anything that violates single "
    "responsibility makes me uncomfortable. Code review is mandatory in "
    "our process.\n\n"
    "Assistant: Got it — I'll keep responsibilities split when proposing "
    "changes to your services.\n\n"
    "User: One more thing: we use Oracle as the primary database with JPA "
    "and Hibernate. I want to ship the v1 of the new event-bus service by "
    "the end of this quarter.\n"
)

SESSION_1_SCRIPT: dict[str, Any] = {
    "extract_turns": [
        # Turn 1 — user introduces themselves
        [
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "identity",
                "candidate_content": "user is a backend Java developer",
                "confidence": 0.92,
                "raw_excerpt": "I'm a backend Java developer",
            },
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "fact",
                "candidate_content": "project uses Spring Boot 2 on Java 11",
                "confidence": 0.88,
                "raw_excerpt": "mostly Spring Boot 2 on Java 11",
            },
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "knowledge",
                "candidate_content": "services deploy to Kubernetes via a CI pipeline",
                "confidence": 0.78,
                "raw_excerpt": "We deploy to Kubernetes through a CI pipeline",
            },
        ],
        # Turn 2 — preferences and constraints
        [
            {
                "signal_type": "preference_signal",
                "candidate_type": "preference",
                "candidate_content": "user prefers lean controllers delegating to a service layer",
                "confidence": 0.86,
                "raw_excerpt": "I prefer lean controllers that delegate to a service layer",
            },
            {
                "signal_type": "constraint_signal",
                "candidate_type": "constraint",
                "candidate_content": "code review is mandatory before merging",
                "confidence": 0.84,
                "raw_excerpt": "Code review is mandatory in our process",
            },
            {
                "signal_type": "preference_signal",
                "candidate_type": "value",
                "candidate_content": "single responsibility principle is non-negotiable",
                "confidence": 0.80,
                "raw_excerpt": "violates single responsibility makes me uncomfortable",
            },
        ],
        # Turn 3 — domain knowledge + goal
        [
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "knowledge",
                "candidate_content": "primary database is Oracle accessed via JPA and Hibernate",
                "confidence": 0.85,
                "raw_excerpt": "Oracle as the primary database with JPA and Hibernate",
            },
            {
                "signal_type": "goal_signal",
                "candidate_type": "goal",
                "candidate_content": "ship v1 of the new event-bus service by end of quarter",
                "confidence": 0.74,
                "raw_excerpt": "ship the v1 of the new event-bus service",
            },
        ],
    ],
    "migrations": [],
}

# ─────────────────────────────────────────────────────────────────────────────
# Session 2 — same user, months later. Two facts are now stale.
# ─────────────────────────────────────────────────────────────────────────────

SESSION_2_TRANSCRIPT = (
    "User: Quick update — we switched from Java 11 to Java 21 and upgraded "
    "the framework to Spring Boot 3 as part of the same change.\n\n"
    "User: The event-bus service shipped last month. I'm now working on a "
    "new search service that uses PostgreSQL — we picked it for that one "
    "because the workload fits better.\n"
)

SESSION_2_SCRIPT: dict[str, Any] = {
    "extract_turns": [
        # Turn 1 — migration: Java 11 -> Java 21, Spring Boot 2 -> Spring Boot 3
        # The raw_excerpt phrasing matters: the extractor's pre-LLM regex
        # gate (mib.extraction.extractor._MIGRATION_RE) only forwards an
        # event to the migration LLM call if the excerpt contains a
        # transition verb ("switched from", "upgraded", "moved from", ...).
        [
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "fact",
                "candidate_content": "project uses Spring Boot 3 on Java 21",
                "confidence": 0.92,
                "raw_excerpt": "switched from Java 11 to Java 21 and upgraded to Spring Boot 3",
            },
        ],
        # Turn 2 — new context, no supersession
        [
            {
                "signal_type": "knowledge_signal",
                "candidate_type": "knowledge",
                "candidate_content": "new search service uses PostgreSQL",
                "confidence": 0.82,
                "raw_excerpt": "new search service that uses PostgreSQL",
            },
        ],
    ],
    # Tell the migration detector the new entry SUPERSEDES an older one.
    # `supersedes_hints` are matched against existing entry content
    # (all hint words must appear in the candidate's content, case-insensitive).
    "migrations": [
        {
            "candidate_content": "project uses Spring Boot 3 on Java 21",
            "polarity": "positive",
            "supersedes_hints": ["Spring Boot 2", "Java 11"],
        },
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────

console = Console()


def _section(title: str) -> None:
    console.print()
    console.print(Rule(f"[bold cyan]{title}[/bold cyan]"))
    console.print()


def _print_active(mib: MIB) -> None:
    table = Table(show_header=True, header_style="bold", title="Active DNA")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Content")
    table.add_column("Conf", justify="right")
    table.add_column("Created", justify="right", style="dim")

    for mem_type in MemoryType:
        entries = mib.store.by_type(mem_type)
        for e in entries:
            table.add_row(
                mem_type.value,
                e.content,
                f"{e.confidence:.2f}",
                e.created_at.isoformat(),
            )
    if table.row_count == 0:
        console.print("[dim](DNA is empty)[/dim]")
    else:
        console.print(table)


def _print_archive(mib: MIB) -> None:
    archived = mib.store.all_archived()
    if not archived:
        console.print("[dim](Archive is empty)[/dim]")
        return
    table = Table(show_header=True, header_style="bold", title="Archive")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Content")
    table.add_column("Reason", style="yellow")
    table.add_column("Archived at", style="dim")
    for a in archived:
        table.add_row(
            a.type.value,
            a.content,
            a.reason.value,
            a.archived_at.isoformat(),
        )
    console.print(table)


def _print_health(mib: MIB) -> None:
    report = mib.status()
    h, c = report.health_score, report.coherence_score
    h_style = "green" if h >= 70 else "yellow" if h >= 40 else "red"
    c_style = "green" if c >= 70 else "yellow" if c >= 40 else "red"
    content = (
        f"[{h_style}]Health   : {h:>3}/100[/{h_style}]\n"
        f"[{c_style}]Coherence: {c:>3}/100[/{c_style}]\n"
        f"Active    : {report.total_active}\n"
        f"Archived  : {report.total_archived}\n"
        f"Pending conflicts : {report.pending_conflicts}\n"
        f"Promotions ready  : {report.promotions_available}"
    )
    console.print(Panel(content, title="Health report", border_style="magenta"))


# ─────────────────────────────────────────────────────────────────────────────
# Demo runner
# ─────────────────────────────────────────────────────────────────────────────


def run_demo(keep: bool = False, as_json: bool = False) -> dict:
    base_dir = Path(tempfile.mkdtemp(prefix="mib-demo-"))
    summary: dict[str, Any] = {"base_dir": str(base_dir)}

    if not as_json:
        console.print(Panel.fit(
            f"[bold]MIB demo session[/bold]\n"
            f"Working directory: [dim]{base_dir}[/dim]\n"
            f"[dim]No API key required — uses a scripted in-process fake LLM.[/dim]",
            border_style="cyan",
        ))

    # ── Session 1 ────────────────────────────────────────────────────────────
    llm = ScriptedLLM(SESSION_1_SCRIPT)
    mib = MIB(agent="demo", base_dir=base_dir, llm_client=llm)

    if not as_json:
        _section("1. SessionStart on a fresh DNA")
        empty_ctx = mib.session_start(topic="introductions")
        console.print(Panel(
            empty_ctx or "[dim](empty — no DNA yet)[/dim]",
            title="injected context", border_style="dim",
        ))

    if not as_json:
        _section("2. SessionEnd — first transcript")
        console.print(Panel(SESSION_1_TRANSCRIPT.strip(), title="transcript", border_style="dim"))

    report_1 = mib.session_end(events=[], session_transcript=SESSION_1_TRANSCRIPT)
    summary["after_session_1"] = {
        "health": report_1.health_score,
        "coherence": report_1.coherence_score,
        "active": report_1.total_active,
        "archived": report_1.total_archived,
    }

    if not as_json:
        _print_active(mib)
        _print_health(mib)

    # ── Session 2 — supersedes Java 11 / Spring Boot 2 entries ──────────────
    llm2 = ScriptedLLM(SESSION_2_SCRIPT)
    mib2 = MIB(agent="demo", base_dir=base_dir, llm_client=llm2)

    if not as_json:
        _section("3. SessionStart on the populated DNA")
        ctx_2 = mib2.session_start(topic="version upgrade")
        console.print(Panel(
            ctx_2 or "[dim](empty)[/dim]",
            title="injected context (second session)", border_style="dim",
        ))

        _section("4. SessionEnd — second transcript supersedes old facts")
        console.print(Panel(SESSION_2_TRANSCRIPT.strip(), title="transcript", border_style="dim"))

    report_2 = mib2.session_end(events=[], session_transcript=SESSION_2_TRANSCRIPT)
    summary["after_session_2"] = {
        "health": report_2.health_score,
        "coherence": report_2.coherence_score,
        "active": report_2.total_active,
        "archived": report_2.total_archived,
    }

    if not as_json:
        _section("5. Final state")
        _print_active(mib2)
        _print_archive(mib2)
        _print_health(mib2)

        _section("Genome snapshot")
        console.print(Panel(mib2.genome(), border_style="magenta"))

    summary["files_written"] = sorted(
        str(p.relative_to(base_dir)) for p in base_dir.rglob("*") if p.is_file()
    )

    if as_json:
        print(json.dumps(summary, indent=2))

    if keep:
        if not as_json:
            console.print(f"\n[green]Kept temp directory:[/green] {base_dir}")
    else:
        shutil.rmtree(base_dir, ignore_errors=True)
        if not as_json:
            console.print(f"\n[dim]Removed temp directory.[/dim] "
                          f"(Pass --keep to inspect the YAML files.)")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true",
                        help="Keep the temp directory after the demo for inspection.")
    parser.add_argument("--json", action="store_true",
                        help="Print only a JSON summary of the run.")
    args = parser.parse_args(argv)
    run_demo(keep=args.keep, as_json=args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
