# Changelog

All notable changes to MIB are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md` for OSS readiness.
- `examples/demo_session.py` — self-contained demo that runs the full pipeline
  on a synthetic transcript with a contradiction, no API key required.
- `docs/demo.svg` and `scripts/render_demo_svg.py` — vector snapshot of the
  demo's final state, embedded at the top of the README. Regenerated from the
  demo via Rich's `Console.save_svg` (no external tools).
- `mib/core/protocols.py` — public `LLMClient` Protocol so third parties can
  plug in any provider that matches the minimal `messages.create(...)` shape.
- `tests/test_redact.py` — positive and negative coverage for the PII regex
  pre-filter (`mib/utils/redact.py`).
- CI matrix now covers Ubuntu, macOS and Windows on Python 3.11 and 3.12.

### Changed
- `anthropic` is no longer a hard dependency. Install with
  `pip install mib-neuralyzer[anthropic]` (or `[ollama]`, `[bedrock]`) to opt
  into a cloud / local provider. The default install is local-only.
- `mib status-line` now writes UTF-8 directly via `sys.stdout.buffer` so the
  warning glyphs (`↑`, `⚑`) no longer crash the Windows console.
- `mib hook session-end` writes a `pipeline_error` flag into
  `~/.mib/agents/<agent>/last_report.json` when the pipeline raises, so the
  status bar can surface the failure instead of showing stale scores.
- `mib/hooks/claude_code.py` no longer truncates the hook payload at 4 KiB —
  large `cwd` / `transcript_path` payloads are now handled correctly.
- `engine._semantic_recall` / `_auto_reinforce` no longer silently swallow
  LLM exceptions; they log a structured entry via `mib.utils.logging`.
- Redaction regexes for OpenAI keys, IBAN and AWS secrets are tightened to
  reduce false positives (see `mib/utils/redact.py`).

### Fixed
- Windows `UnicodeEncodeError` when the status line contained the `↑` or
  `⚑` glyph under the default `cp1252` console encoding.

## [0.1.0] — initial public release

First public alpha. Documented behaviour:

- 8-typed DNA store under `~/.mib/`, atomic YAML writes, weekly snapshots.
- Claude Code `SessionStart` / `SessionEnd` hooks, status-bar integration.
- GitHub Copilot integration via `copilot-instructions.md` + `mib copilot-sync`.
- Two-pass LLM extraction, severity-weighted coherence, decay-with-reinforce,
  semantic archive recall, the Neuralyzer.
- Adaptive `mib learn` with a 10% shadow-hold control arm.
- Optional MCP server (`mib serve`).
