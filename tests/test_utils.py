"""
Tests for mib.utils.banner, mib.utils.lock, mib.utils.logging (rotation edge cases).
"""
from __future__ import annotations
import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from mib.utils.banner import (
    _should_suppress,
    print_banner,
    print_banner_small,
    print_tagline,
)
from mib.utils.logging import _rotate, log_error, recent_error
from mib.utils.lock import file_lock


# ── banner._should_suppress ───────────────────────────────────────────────────

def test_should_suppress_when_env_var_set():
    with patch.dict(os.environ, {"MIB_NO_BANNER": "1"}):
        assert _should_suppress() is True


def test_should_suppress_when_not_tty(capsys):
    assert _should_suppress() is True


def test_should_suppress_false_when_tty_and_no_env():
    mock_stream = type("S", (), {"isatty": lambda self: True})()
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("MIB_NO_BANNER", None)
        with patch("mib.utils.banner.sys.stdout", mock_stream):
            assert _should_suppress() is False


def test_should_suppress_stream_raises_attribute_error():
    mock_stream = type("S", (), {"isatty": lambda self: (_ for _ in ()).throw(AttributeError())})()
    with patch("mib.utils.banner.sys.stdout", mock_stream):
        assert _should_suppress() is True


# ── banner print functions ────────────────────────────────────────────────────

def test_print_banner_suppressed_in_tests(capsys):
    print_banner()
    captured = capsys.readouterr()
    assert captured.out == ""


def test_print_banner_small_suppressed_in_tests(capsys):
    print_banner_small()
    captured = capsys.readouterr()
    assert captured.out == ""


def test_print_tagline_suppressed_in_tests(capsys):
    print_tagline()
    captured = capsys.readouterr()
    assert captured.out == ""


def test_print_banner_runs_fallback_path(capsys):
    with patch("mib.utils.banner._should_suppress", return_value=False), \
         patch("mib.utils.banner.Console") as mock_con:
        mock_con.return_value.print.side_effect = Exception("rich broken")
        print_banner()
    captured = capsys.readouterr()
    assert len(captured.out) > 0


def test_print_banner_small_runs_fallback_path(capsys):
    with patch("mib.utils.banner._should_suppress", return_value=False), \
         patch("mib.utils.banner.Console") as mock_con:
        mock_con.return_value.print.side_effect = Exception("rich broken")
        print_banner_small()
    captured = capsys.readouterr()
    assert "M.I.B" in captured.out


def test_print_tagline_runs_fallback_path(capsys):
    with patch("mib.utils.banner._should_suppress", return_value=False), \
         patch("mib.utils.banner.Console") as mock_con:
        mock_con.return_value.print.side_effect = Exception("rich broken")
        print_tagline()
    captured = capsys.readouterr()
    assert "M . I . B" in captured.out


# ── logging._rotate ───────────────────────────────────────────────────────────

def test_rotate_creates_numbered_files(tmp_path):
    log = tmp_path / "mib_error.log"
    log.write_text("original content", encoding="utf-8")
    _rotate(log)
    rotated = log.with_suffix(".log.1")
    assert rotated.exists()
    assert rotated.read_text() == "original content"


def test_rotate_shifts_existing_numbered_files(tmp_path):
    log = tmp_path / "mib_error.log"
    log1 = tmp_path / "mib_error.log.1"
    log2 = tmp_path / "mib_error.log.2"
    log.write_text("new", encoding="utf-8")
    log1.write_text("old-1", encoding="utf-8")
    _rotate(log)
    assert log2.read_text() == "old-1"
    assert log1.read_text() == "new"


def test_rotate_drops_oldest_file(tmp_path):
    log = tmp_path / "mib_error.log"
    log.write_text("new", encoding="utf-8")
    for i in range(1, 4):
        (tmp_path / f"mib_error.log.{i}").write_text(f"old-{i}", encoding="utf-8")
    _rotate(log)
    assert (tmp_path / "mib_error.log.3").exists()


def test_log_error_multiple_entries(tmp_path):
    log = tmp_path / "mib_error.log"
    with patch("mib.utils.logging._LOG_PATH", log):
        for i in range(3):
            try:
                raise ValueError(f"error {i}")
            except ValueError as e:
                log_error("session-end", "user", e)
    content = log.read_text()
    assert content.count("hook:session-end") == 3


def test_recent_error_false_for_old_file(tmp_path):
    log = tmp_path / "mib_error.log"
    log.write_text("old error", encoding="utf-8")
    old_time = time.time() - 7200
    os.utime(log, (old_time, old_time))
    with patch("mib.utils.logging._LOG_PATH", log):
        assert recent_error(within_hours=1) is False


# ── file_lock ─────────────────────────────────────────────────────────────────

def test_file_lock_acquires_and_releases(tmp_path):
    lock_path = tmp_path / ".lock"
    with file_lock(lock_path, timeout=2.0):
        assert lock_path.exists()
    assert lock_path.exists()


def test_file_lock_creates_parent_dirs(tmp_path):
    lock_path = tmp_path / "nested" / "dir" / ".lock"
    with file_lock(lock_path, timeout=2.0):
        assert lock_path.exists()


def test_file_lock_sequential_acquisitions(tmp_path):
    lock_path = tmp_path / ".lock"
    results = []
    for i in range(3):
        with file_lock(lock_path, timeout=2.0):
            results.append(i)
    assert results == [0, 1, 2]


@pytest.mark.skip(reason=(
    "Threading-based lock contention is unreliable across CI runners: "
    "on Linux fcntl release races with thread teardown (Bad file descriptor); "
    "on Windows msvcrt.locking semantics differ. Use multiprocessing-based "
    "contention test instead (planned in F7-I1-T4)."
))
def test_file_lock_timeout_when_held(tmp_path):
    lock_path = tmp_path / ".lock"
    acquired = threading.Event()
    release = threading.Event()

    def hold_lock():
        with file_lock(lock_path, timeout=5.0):
            acquired.set()
            release.wait(timeout=3.0)

    t = threading.Thread(target=hold_lock)
    t.start()
    acquired.wait(timeout=2.0)

    with pytest.raises(TimeoutError):
        with file_lock(lock_path, timeout=0.1):
            pass

    release.set()
    t.join(timeout=3.0)


# ── mcp_server._write_last_report ─────────────────────────────────────────────

def test_write_last_report(tmp_path):
    from mib.mcp_server import _write_last_report
    from unittest.mock import MagicMock

    report = MagicMock()
    report.health_score = 80
    report.coherence_score = 75
    report.pending_conflicts = 1
    report.promotions_available = 2

    report_path = tmp_path / ".mib" / "agents" / "user" / "last_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    import mib.mcp_server as _mod
    original_path = _mod.Path

    class _PatchedPath(type(tmp_path)):
        @classmethod
        def home(cls):
            return tmp_path

    _mod.Path = _PatchedPath
    try:
        _write_last_report("user", report)
    finally:
        _mod.Path = original_path

    assert report_path.exists()
    data = json.loads(report_path.read_text())
    assert data["health_score"] == 80
    assert data["coherence_score"] == 75


def test_write_last_report_silent_on_error(tmp_path):
    from mib.mcp_server import _write_last_report
    from unittest.mock import MagicMock

    report = MagicMock()
    # Path that cannot be written
    with patch("mib.mcp_server.Path.home", return_value=Path("/nonexistent/readonly")):
        _write_last_report("user", report)
