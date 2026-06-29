"""
MIB MCP server — exposes MIB memory operations as MCP tools.

Claude Code (or any MCP client) can call these tools during a session to
push events into MIB in real time, query DNA health, and trigger the
end-of-session pipeline — without relying on the SessionEnd hook alone.

Transport: stdio (default, works with Claude Code mcpServers config)

Tools exposed:
  mib_session_end   — run the full pipeline on a transcript
  mib_status        — health + coherence scores
  mib_genome        — compact DNA snapshot
  mib_reinforce     — buffer reinforcement for a memory entry
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional


def run_mcp_server(agent: str = "user", port: Optional[int] = None) -> None:
    try:
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp import types
    except ImportError:
        print(
            json.dumps({"error": "mcp package not installed. Run: pip install mib-neuralyzer[mcp]"}),
            file=sys.stderr,
        )
        sys.exit(1)

    from mib.core.engine import MIB
    from mib.cli import _build_llm_client

    mib = MIB(agent=agent, llm_client=_build_llm_client())
    server = Server("mib")

    # ── tool list ─────────────────────────────────────────────────────────────

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="mib_session_end",
                description=(
                    "Run the full MIB end-of-session pipeline on the current transcript. "
                    "Extracts memory events, applies decay, resolves conflicts, runs "
                    "Neuralyzation if triggered, and returns the updated health report. "
                    "Call this once at the end of each conversation with the full transcript."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "transcript": {
                            "type": "string",
                            "description": "The full session transcript (Human/Assistant turns).",
                        }
                    },
                    "required": ["transcript"],
                },
            ),
            types.Tool(
                name="mib_status",
                description=(
                    "Return the current DNA health report: health score, coherence score, "
                    "active entry count, pending conflicts, and trigger state. "
                    "Use this to check if Neuralyzation is needed or to report DNA state to the user."
                ),
                inputSchema={"type": "object", "properties": {}},
            ),
            types.Tool(
                name="mib_genome",
                description=(
                    "Return a compact snapshot of the active DNA: top entries per memory type "
                    "with health and coherence scores. Use this to show the user what MIB "
                    "currently knows about them."
                ),
                inputSchema={"type": "object", "properties": {}},
            ),
            types.Tool(
                name="mib_reinforce",
                description=(
                    "Buffer a reinforcement signal for a memory entry that was referenced or "
                    "confirmed during this session. Lightweight — no disk I/O until session_end. "
                    "Call this when you notice the user confirming or relying on a known fact."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "entry_id": {
                            "type": "string",
                            "description": "The ID of the memory entry to reinforce (from the DNA context).",
                        }
                    },
                    "required": ["entry_id"],
                },
            ),
        ]

    # ── tool handlers ─────────────────────────────────────────────────────────

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:

        if name == "mib_session_end":
            transcript = arguments.get("transcript", "")
            report = mib.session_end(events=[], session_transcript=transcript)
            _write_last_report(agent, report)
            result = {
                "health_score":         report.health_score,
                "coherence_score":      report.coherence_score,
                "total_active":         report.total_active,
                "total_archived":       report.total_archived,
                "pending_conflicts":    report.pending_conflicts,
                "promotions_available": report.promotions_available,
                "trigger_fired":        report.trigger_score.should_fire,
            }
            return [types.TextContent(type="text", text=json.dumps(result))]

        if name == "mib_status":
            report = mib.status()
            result = {
                "health_score":         report.health_score,
                "coherence_score":      report.coherence_score,
                "total_active":         report.total_active,
                "total_archived":       report.total_archived,
                "pending_conflicts":    report.pending_conflicts,
                "promotions_available": report.promotions_available,
                "trigger_score":        report.trigger_score.total,
                "should_neuralyze":     report.trigger_score.should_fire,
            }
            return [types.TextContent(type="text", text=json.dumps(result))]

        if name == "mib_genome":
            snapshot = mib.genome()
            return [types.TextContent(type="text", text=snapshot)]

        if name == "mib_reinforce":
            entry_id = arguments.get("entry_id", "")
            if entry_id:
                mib.stop([entry_id])
            return [types.TextContent(type="text", text=json.dumps({"reinforced": entry_id}))]

        return [types.TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]

    # ── launch ────────────────────────────────────────────────────────────────

    import asyncio

    async def _run():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(_run())


# ── helpers ───────────────────────────────────────────────────────────────────

def _write_last_report(agent: str, report) -> None:
    report_path = Path.home() / ".mib" / "agents" / agent / "last_report.json"
    try:
        data = {
            "health_score":         report.health_score,
            "coherence_score":      report.coherence_score,
            "pending_conflicts":    report.pending_conflicts,
            "promotions_available": report.promotions_available,
        }
        report_path.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass
