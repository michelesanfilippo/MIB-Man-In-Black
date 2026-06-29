# Contributing to MIB

Thanks for considering a contribution. MIB is an early-stage project — feedback,
bug reports and small PRs are the most valuable things you can offer right now.

## Quick start

```bash
git clone https://github.com/<your-fork>/mib.git
cd mib
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -m "not slow"
```

A passing fast suite (`pytest -m "not slow"`) takes under 10 seconds on a
laptop. The full suite, including benchmarks and long-horizon scenarios,
takes a few minutes.

## What we accept

| Kind of PR                       | How to file                                                  |
|----------------------------------|--------------------------------------------------------------|
| Bug fix with a regression test   | Open a PR directly                                           |
| New feature                      | Open an issue first — small designs are easier to review      |
| Refactor with no behavior change | Open a PR; explain *why* in the description                   |
| Documentation fix                | Open a PR directly                                           |
| New LLM provider adapter         | See `mib/providers/ollama.py` for the contract               |

## Code conventions

- Python 3.11+ only. `from __future__ import annotations` everywhere.
- Type hints on every public function. Private helpers may skip them when the
  reader can infer the type at a glance.
- All file I/O uses `encoding="utf-8"` explicitly. No platform defaults.
- All paths use `pathlib.Path`, never `os.path.join` or string concatenation.
- New regex patterns in `mib/utils/redact.py` must come with a positive
  *and* negative test in `tests/test_redact.py`.

## Tests

- New features must include tests under `tests/`.
- Tests that need an LLM must use the fake clients from `tests/conftest.py`,
  not the real Anthropic or Ollama clients.
- Slow tests (>1s) must be marked `@pytest.mark.slow` so CI can skip them.

## Commit hygiene

- One logical change per commit.
- Imperative present tense: "fix race in session_end", not "fixed race".
- Mention the file or subsystem in the first line when it helps the reader.

## Release process

Releases are tagged from `main` via `.github/workflows/release.yml`. Patch
versions auto-bump on merge to `main`. Minor and major bumps are done
manually by editing `pyproject.toml`.

## Regenerating the SVG assets

Both `docs/banner.svg` and `docs/demo.svg` are generated from the source code.
Regenerate them after relevant changes:

```bash
python scripts/render_banner_svg.py   # README header banner (gradient colours)
python scripts/render_demo_svg.py     # demo final-state snapshot
```

Both scripts use Rich's built-in `Console.save_svg` — no external tools, no
Node.js required. Commit the regenerated files alongside the code change.

## Reporting a security issue

Do not open a public issue. Email the maintainer (see `pyproject.toml`).
