"""
Tests for mib.mcp_server — verify the server registers four tools with the
expected names/schemas, and that each tool handler returns valid JSON.

We mock the `mcp` SDK so the test runs without the optional dependency
installed.
"""
from __future__ import annotations
import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


class _FakeTextContent:
    def __init__(self, *, type: str, text: str):
        self.type = type
        self.text = text


class _FakeServer:
    """Capture the @list_tools and @call_tool handlers for direct invocation."""
    def __init__(self, name: str):
        self.name = name
        self._list_tools_fn = None
        self._call_tool_fn = None

    def list_tools(self):
        def deco(fn):
            self._list_tools_fn = fn
            return fn
        return deco

    def call_tool(self):
        def deco(fn):
            self._call_tool_fn = fn
            return fn
        return deco

    async def run(self, *_args, **_kwargs):
        return None

    def create_initialization_options(self):
        return {}


@pytest.fixture
def fake_mcp_modules(monkeypatch):
    fake_server_mod = MagicMock()
    fake_server_mod.Server = _FakeServer

    fake_stdio_mod = MagicMock()

    class _StdioCtx:
        async def __aenter__(self): return (None, None)
        async def __aexit__(self, *args): return False

    fake_stdio_mod.stdio_server = lambda: _StdioCtx()

    fake_types = SimpleNamespace(
        Tool=lambda **kwargs: SimpleNamespace(**kwargs),
        TextContent=_FakeTextContent,
    )

    fake_mcp = MagicMock()
    fake_mcp.types = fake_types

    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "mcp.server.stdio", fake_stdio_mod)


@pytest.fixture
def fake_mib(monkeypatch):
    """Patch MIB engine + _build_llm_client so no real I/O happens."""
    fake_engine = MagicMock()

    report = SimpleNamespace(
        health_score=80, coherence_score=75,
        total_active=10, total_archived=5,
        pending_conflicts=0, promotions_available=1,
        trigger_score=SimpleNamespace(total=0.3, should_fire=False),
    )
    fake_engine.session_end.return_value = report
    fake_engine.status.return_value = report
    fake_engine.genome.return_value = "<MIB_DNA>snapshot</MIB_DNA>"
    fake_engine.stop = MagicMock()

    fake_engine_cls = MagicMock(return_value=fake_engine)

    monkeypatch.setattr("mib.mcp_server._write_last_report", lambda agent, report: None)
    with patch("mib.core.engine.MIB", fake_engine_cls), \
         patch("mib.cli._build_llm_client", return_value=None):
        yield fake_engine


def _capture_server(fake_mib):
    """Run run_mcp_server up to (but not including) asyncio.run, returning
    the FakeServer instance with handlers wired."""
    from mib import mcp_server

    captured = {}

    class _PatchedServer(_FakeServer):
        def __init__(self, name):
            super().__init__(name)
            captured["server"] = self

    # Patch the Server symbol the function imports lazily
    sys.modules["mcp.server"].Server = _PatchedServer

    # `asyncio` is imported INSIDE run_mcp_server, so we patch the stdlib symbol
    # globally for the duration of the call. Replace `run` with a no-op that
    # closes the coroutine to avoid "coroutine was never awaited" warnings.
    import asyncio as _real_asyncio
    original_run = _real_asyncio.run
    _real_asyncio.run = lambda coro: coro.close()
    try:
        mcp_server.run_mcp_server(agent="user")
    finally:
        _real_asyncio.run = original_run

    return captured["server"]


def test_list_tools_returns_four(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    tools = asyncio.run(server._list_tools_fn())
    names = {t.name for t in tools}
    assert names == {"mib_session_end", "mib_status", "mib_genome", "mib_reinforce"}


def test_mib_status_returns_json(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    blocks = asyncio.run(server._call_tool_fn("mib_status", {}))
    payload = json.loads(blocks[0].text)
    assert payload["health_score"] == 80
    assert payload["coherence_score"] == 75
    assert payload["should_neuralyze"] is False


def test_mib_genome_returns_snapshot(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    blocks = asyncio.run(server._call_tool_fn("mib_genome", {}))
    assert "MIB_DNA" in blocks[0].text


def test_mib_session_end_invokes_engine(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    blocks = asyncio.run(server._call_tool_fn(
        "mib_session_end", {"transcript": "Human: hi\nAssistant: hello"}
    ))
    payload = json.loads(blocks[0].text)
    assert payload["health_score"] == 80
    assert payload["trigger_fired"] is False
    fake_mib.session_end.assert_called_once()


def test_mib_reinforce_calls_stop(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    blocks = asyncio.run(server._call_tool_fn(
        "mib_reinforce", {"entry_id": "k-42"}
    ))
    payload = json.loads(blocks[0].text)
    assert payload["reinforced"] == "k-42"
    fake_mib.stop.assert_called_once_with(["k-42"])


def test_mib_reinforce_no_id_skips_stop(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    fake_mib.stop.reset_mock()
    blocks = asyncio.run(server._call_tool_fn(
        "mib_reinforce", {"entry_id": ""}
    ))
    json.loads(blocks[0].text)  # valid JSON
    fake_mib.stop.assert_not_called()


def test_unknown_tool_returns_error_json(fake_mcp_modules, fake_mib):
    server = _capture_server(fake_mib)
    blocks = asyncio.run(server._call_tool_fn("does_not_exist", {}))
    payload = json.loads(blocks[0].text)
    assert "error" in payload


def test_run_mcp_server_without_mcp_installed(monkeypatch, capsys):
    """If the `mcp` package is missing, the function should exit with a hint."""
    for mod in ("mcp", "mcp.server", "mcp.server.stdio"):
        monkeypatch.setitem(sys.modules, mod, None)

    from mib.mcp_server import run_mcp_server

    with pytest.raises(SystemExit) as exc:
        run_mcp_server(agent="user")
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "mcp package not installed" in captured.err
