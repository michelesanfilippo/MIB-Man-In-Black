<div align="center">

<img src="docs/banner.svg" alt="MIB banner" width="680" />

# MIB — Man In Black

**Persistent memory curation and identity inference for AI agents.**

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)]()
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)]()
[![Claude Code](https://img.shields.io/badge/Claude%20Code-hook--native-black.svg)]()
[![GitHub Copilot](https://img.shields.io/badge/GitHub%20Copilot-compatible-blue.svg)]()

*Agents don't get smarter by remembering more. They get smarter by remembering better.*
*Less memory = better work*


</div>

---

## What is MIB?

MIB is a **Truth Maintenance System** for agent memory.

It runs between sessions — not inside them. It takes everything an agent has ever observed about a user, decides what is still true, what has expired, and what has evolved into something more fundamental. What remains is a curated, typed, confidence-weighted DNA that gets injected back into context on the next session start.

The pipeline:

```
Events → Knowledge → Patterns → Identity
   ↑          ↑          ↑           │
   └──────────┴──────────┴───────────┘
          (Identity filters new events)
```

---

## Where it fits

| Tool | Acts | Does |
|---|---|---|
| **Caveman** | Inside the session | Manages the active context window |
| **Headroom** | Every API call | Compresses tokens per request |
| **Ponytail** | Inside the session | Context window compression |
| **OTHERS..** | ... | ... |
| **MIB** | **Between sessions** | Curates persistent memory, builds identity |

MIB is **orthogonal** to all three. Use them together.

---

## What MIB actually does

### Memory pipeline

Raw session events are extracted, classified by type, and promoted up the pipeline as evidence accumulates across sessions:

| Type | Promoted from | Example | Decay |
|---|---|---|---|
| `identity` | pattern / value | "senior backend Java developer" | none (λ=0) |
| `value` | — | "quality over velocity" | very slow |
| `constraint` | fact | "no direct push to main" | slow |
| `pattern` | knowledge / preference | "analysis before code" | slow |
| `fact` | — | "project uses Java 17" | slow |
| `knowledge` | event | "IBM MQ needs correlationId" | medium |
| `preference` | event | "short methods, <20 lines" | medium |
| `goal` | event | "ship v1 by end of July" | fast |

Promotion requires minimum sessions at level, minimum confidence, and zero pending conflicts.

### The Neuralyzer

The core operation. Runs automatically when the composite trigger score exceeds the threshold — or manually:


### Confidence decay

Every entry has a type-specific decay rate. Knowledge fades if not reinforced. Identity entries are permanent until explicitly removed or superseded. An entry reinforced in conversation gains confidence; one never mentioned again decays toward archival.

```
confidence(t) = confidence₀ · e^(-λ_type · Δt) + reinforcement_bonus
```

Reinforcement is automatic: at `SessionEnd`, MIB uses Haiku to match transcript content against active entries and restarts their decay clock — no manual annotation required.

### Conflict detection and resolution

MIB detects contradictions using heuristic rules (negation markers, mutually exclusive technology groups). Resolution respects two rules:

- **Confidence gap > 0.10** — higher confidence wins.
- **Gap ≤ 0.10** — newer entry wins (it is almost certainly an update of the older one).

Coherence scoring is **severity-weighted**: an identity conflict (severity ×3.0) drops coherence far more than a knowledge conflict (severity ×1.0), because the agent acts on identity entries with full trust.

### Context injection hierarchy

At `SessionStart`, MIB injects the DNA into the agent's context in a fixed hierarchy:

```
[IDENTITY]    — most stable, highest weight → injected first
[VALUE]
[CONSTRAINT]
[PATTERN]
[FACT]
[KNOWLEDGE]
[PREFERENCE]
[GOAL]        — most volatile, lowest weight → injected last
```

Each entry includes confidence and session count so the agent can calibrate trust:
```
  - user is a senior backend Java developer  (conf:0.92, 12s)
  - project uses IBM MQ for async messaging  (conf:0.87, 4s)
```

A configurable token budget cap (default ~1500 tokens) prevents the DNA from bloating the context window regardless of how many entries have accumulated.

### Semantic recall (ACR)

Nothing is permanently deleted. Archived entries carry `recall_triggers` for keyword-based recall. When the session topic is provided, MIB first attempts keyword matching; if that finds nothing, it uses Haiku for semantic matching against the archive. Only entries relevant to the current topic are re-injected.

### Adaptive calibration (mib learn)

After each session, MIB mines the transcript for correction patterns, stale references, and recall misses. Adjustments use an adaptive step: if the same signal fires for 3+ consecutive sessions, the correction rate doubles (`WEIGHT_DELTA_ACCEL = 0.08` vs base `0.04`).

### Control arm

Every 10th archival decision is held as `shadow_hold`. After 5 sessions, MIB checks if the entry was referenced. Archival thresholds adjust accordingly, with zero user impact.

---

## Token savings

Measured against naive append-only memory (all entries injected flat, no curation):

**Gross injection savings** (context tokens at SessionStart):

| Horizon | Naive inject/session | MIB inject/session | MIB overhead/session¹ | Net saving/session |
|---|---|---|---|---|
| Single session | 1,492 | 338 | ~800 | ~354 (**24%**) |
| Session 10 | 3,042 | 348 | ~800 | ~1,894 (**62%**) |
| Day 30 | 3,370 | 344 | ~800 | ~2,226 (**66%**) |
| Day 90 | 10,120 | 344 | ~800 | ~8,976 (**89%**) |
| Day 180 | 20,306 | 346 | ~800 | ~19,160 (**94%**) |

The gap compounds over time because naive memory grows unboundedly while MIB keeps DNA at a stable size.

> ¹ MIB overhead = Haiku LLM calls during `session_end` (extraction, privacy filter, auto-reinforce, identity inference). Measured with `TokenCountingLLM` wrapper; ~800 tokens/session average on a typical transcript. Break-even: ~3 sessions.
>
> Token model: 1 token = 4 chars. Naive baseline = flat append-only dump, no ordering, no curation.  
> Run `pytest benchmarks/bench_token_savings.py -v -s` to reproduce on your machine.

---

## Benchmark results

> **Honest disclosure first.** The numbers below come from synthetic, scripted
> scenarios — not from a live, blind A/B against real production agents. They
> measure MIB's *internal mechanics* (decay, conflict resolution, archive
> recall, token footprint at injection time) against a naïve append-only
> baseline implemented in the same harness. The LLM-driven steps are either
> mocked (token-savings benchmark) or driven by deterministic small-model
> stubs. Re-run them yourself with `pytest benchmarks/ -v -s` — the harness
> is the only source of truth.

| Metric | Naïve baseline | MIB (same harness) |
|---|---|---|
| Truth accuracy (scripted contradiction test) | up to 80% | **100%** |
| Contradictions surviving 1 session | reference | **−20%** |
| Coherence error rate (severity-weighted, scripted) | 80% | **64%** (−16 pts) |
| DNA size after 180 sessions | reference | **−60% entries** |
| Identity resilience vs low-conf contradiction | n/a | **100%** |
| Injection-time tokens at day 180 | reference | **up to 98%** smaller |

**What "up to" means.** It's the best case observed on a single seed of the
scripted scenario. Worst-case savings on a 30-day horizon are around 24%
(break-even is ~3 sessions). The numbers are reproducible — they're not
cherry-picked from a single run, but they are scenario-specific.

**What's measured and what isn't.**

- ✅ **Injection-time tokens** — actual `len() / 4` on the rendered DNA blob.
- ✅ **DNA size** — entry counts in the YAML store.
- ✅ **Conflict / coherence math** — runs against deterministic fixtures.
- ⚠️ **LLM call cost** — the token-savings bench mocks the LLM
  (`TokenCountingLLM`) so the ~800-token overhead figure is a model, not a
  measurement. The pipeline does run end-to-end; only the model response is
  synthetic.
- ❌ **End-user agent quality** — *not* measured here. MIB curates memory;
  whether your downstream agent answers better is a separate experiment.

---

## Privacy and data flow

| Mode | Data leaves your machine? | Notes |
|---|---|---|
| **Local-only** (no LLM) | No | Decay, conflicts, Neuralyzation work. No event extraction. |
| **Ollama** | No | Transcript sent to local Ollama process only. Fully private. |
| **Anthropic API** | Yes — transcript fragments | Sent to `api.anthropic.com` for extraction, privacy filtering, identity inference. |
| **Bedrock gateway** | Yes — transcript fragments | Sent to your configured corporate gateway. |

**Regex pre-filter** runs before every LLM call and redacts emails, API keys, JWTs, IBANs, Italian codice fiscale, and private IPs — regardless of which provider you use.

To use MIB with zero cloud exposure, configure Ollama during `mib setup` or run `mib config set provider ollama`.

---

## Platform compatibility

MIB runs on **Windows, macOS, and Linux** without modification.

- All paths use `pathlib.Path` — no hardcoded separators.
- DNA is stored in `~/.mib/` (`Path.home() / ".mib"`): resolves to `C:\Users\NAME\.mib\` on Windows and `/Users/NAME/.mib/` on macOS/Linux.
- All file I/O uses `encoding="utf-8"` explicitly — no platform-default encoding surprises.
- The `mib` CLI entry point is registered via `pyproject.toml` and works as `mib.exe` on Windows and `mib` on macOS/Linux after install.

---

## Quick start — one command

```bash
pip install mib-neuralyzer
mib setup
```

`mib setup` walks you through everything interactively.

After setup, MIB is fully operational. No other configuration required.

> **note:** after `pip install`, if `mib` is not found, run the setup wizard once to get PATH instructions, or use `python -m mib` as a drop-in replacement for any `mib` command.

### Try MIB in 30 seconds (no API key)

![MIB demo — final state after two sessions](docs/demo.svg)

The repo ships with a self-contained, fully offline demo that runs the entire
pipeline on a synthetic transcript with a built-in conflict
(`Java 11 → Java 21`, `Spring Boot 2 → Spring Boot 3`):

```bash
git clone https://github.com/<owner>/mib.git
cd mib
pip install -e .
python examples/demo_session.py            # rich, human-friendly output
python examples/demo_session.py --json     # machine-readable summary
python examples/demo_session.py --keep     # keep the temp DNA dir to inspect
```

You'll see:

- the empty DNA at first SessionStart,
- the typed entries created at SessionEnd,
- the second session **superseding** the stale facts (Spring Boot 2 / Java 11
  move to the archive, Spring Boot 3 / Java 21 take their place),
- the final genome snapshot, archive listing, and health report.

The demo uses a tiny **scripted in-process LLM** — no Anthropic / Ollama
required. It's the fastest way to see what MIB actually does end-to-end.

### Provider extras

The default `pip install mib-neuralyzer` is **local-only** — no cloud SDK is
pulled in. Opt into a provider when you install:

```bash
pip install "mib-neuralyzer[anthropic]"   # Anthropic API or Bedrock-compatible gateway
pip install "mib-neuralyzer[ollama]"      # Local Ollama (uses stdlib urllib, no extra deps)
pip install "mib-neuralyzer[all]"         # Anthropic + sentence-transformers + MCP
```

---

## Running MIB commands

All `mib` commands run from a terminal — CMD, PowerShell, or Bash. You can use them inside **claude** using **!**.

Try `mib --version` or `mib --help`

Once `mib setup` is done and hooks are installed, MIB runs **fully automatically**.

---

## Installation

**From PyPI:**
```bash
pip install mib-neuralyzer
```

**Windows PATH (one-time fix if `mib` command is not found):**

After `pip install`, Python scripts are installed to a `Scripts` directory that may not be on your PATH. Two options:

```powershell
# Option 1 — add Scripts to PATH for this session
$env:PATH += ";$((python -c 'import sys; print(sys.prefix)'))\Scripts"

# Option 2 — use python -m mib as a drop-in for all mib commands
python -m mib setup
python -m mib status
```


Just `mib setup` do it for you.


**Verify**: start a Claude Code session and look for `<MIB_DNA>` in the system context, and `MIB  H:xx  C:xx` after the session ends.

---

## Claude Code — fully automatic

When hooks are installed, MIB runs with **zero manual steps**:

| Event | What happens |
|---|---|
| Session starts | `SessionStart` hook injects DNA into context |
| Session ends | `SessionEnd` hook reads the session JSONL from `~/.claude/projects/`, reconstructs the transcript automatically, and runs the full pipeline |

No MCP server required. No `--transcript` flag required. The hook finds the transcript on its own.

```bash
mib install --hook claude-code --agent user
```

---

## GitHub Copilot

Copilot has no session hooks. MIB integrates via `copilot-instructions.md` (read at every chat start) and a manual end-of-session sync command:

```bash
# Install once — writes DNA to .github/copilot-instructions.md
mib install --hook copilot --agent user

# After each chat session — run the pipeline and refresh the context file
mib copilot-sync --agent user

# With transcript for full event extraction and learning
mib copilot-sync --transcript "User: ... Assistant: ..."

# Or pipe from a file
cat session.txt | mib copilot-sync
```

Both tools share the same DNA. Claude Code sessions update it automatically; Copilot reads it at every chat start.

---

## CLI reference

```bash
# Setup
mib setup                                        # first-run wizard: profile + provider + hooks
mib init [--agent <profile>]                     # initialize DNA store only
mib install --hook claude-code [--agent <profile>]  # install hooks into .claude/settings.json
mib install --hook copilot     [--agent <profile>]  # write DNA to .github/copilot-instructions.md
mib set-statusbar [--editor auto|claude|copilot] # install MIB status bar into editor

# Daily use
mib status    [--agent <profile>]   # health, coherence, trigger score
mib diff      [--agent <profile>]   # what changed in DNA since last session
mib genome    [--agent <profile>]   # compact DNA snapshot
mib why <id>  [--agent <profile>]   # provenance of a specific entry

# Neuralyzation
mib neuralyze           [--agent <profile>]  # run Neuralyzation
mib neuralyze --explain [--agent <profile>]  # preview without applying

# Hooks (called automatically by Claude Code — not needed manually)
mib hook session-start --agent <profile>
mib hook session-end   --agent <profile>   # auto-reads transcript from session JSONL

# GitHub Copilot sync (manual — Copilot has no session hooks)
mib copilot-sync                    [--agent <profile>]  # pipeline + refresh copilot-instructions.md
mib copilot-sync --transcript "..."  [--agent <profile>]  # with transcript for event extraction
cat session.txt | mib copilot-sync  [--agent <profile>]  # piped from file

# Advanced
mib serve  [--agent <profile>]  # start as MCP server (requires mib[mcp])
mib help                        # full command list with categories
```

---

## DNA structure

```
~/.mib/
  agents/
    user/                  # personal DNA — shared across all AI tools (Claude Code, Copilot, …)
      identity.yaml
      values.yaml
      constraints.yaml
      patterns.yaml
      facts.yaml
      knowledge.yaml
      preferences.yaml
      goals.yaml
      archive/             # archived entries (keyword + semantic recall)
      telemetry/           # trigger weights, decay rates, learn log
    planner/               # optional: isolated DNA for autonomous agents
    reviewer/              # each gets its own profile via: mib init --agent <name>
  shared/                  # user-level constraints and values (read-only by agents)
    constraints.yaml
    values.yaml
```

The `user` profile is the default for all commands and hooks. Custom agent profiles exist only for autonomous agents that need isolated DNA — not for different AI tools. Claude Code and Copilot always share `user`.

---

## Memory health

Two live metrics after every session:

```
MIB  H:84  C:91
     │     └── coherence (internal consistency, severity-weighted)
     └──────── health (overall DNA quality)
```

**Health (0–100)** drops when entries decay below threshold, stagnate at a promotion level too long, or accumulate unresolved conflicts.

**Coherence (0–100)** measures internal consistency weighted by entry type severity:

| Type | Severity multiplier |
|---|---|
| identity | ×3.0 |
| value | ×2.5 |
| constraint | ×2.0 |
| pattern | ×1.5 |
| fact / knowledge | ×1.0 |
| preference / goal | ×0.8 |

High health + low coherence = the agent is confident but internally contradictory. This is the most dangerous state.

---

## Test suite

```bash
# Fast suite (< 10s) — run on every change
pytest -m "not slow"

# Full suite including long-horizon benchmarks
pytest

# Benchmarks only
pytest benchmarks/ -v -s

# Standalone report with token savings numbers
python benchmarks/mib_report.py
python benchmarks/mib_report.py --json   # machine-readable
```

---

## License

MIT License
