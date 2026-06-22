```
####*****###***##******************#######***************************************************######################################
####*#**#******##****************#########****#*********************++*********************##################**###*################
####******#****#####****************#######**#******************++++++++====+++******#####*#################****#####*****#######**
####################*****************************************************+++++=+++**########################**#####****************
######################################******************************########*****+++**######################***********************
#################################**********************##*################**##*##***++**##***###########***************************
############################**************************##########*******+++====++**##*****#*####************************************
###################***#######************************##########*****+++++===------=*##****###**************************************
###############################*********************#######********+++++====----::--=*#***###############**************************
##################################***************########********++++++====---:::::--=+#*#####################********#************
###################*####################**##******######*##******++++++==--:::::::----=*+**############******##***############*****
#######**************####*##############**********######********++======--:::-:::::----+**#***#*************######################*
####**********************#*******####*#***********####**#######**+=====--::::--::::---=*########*********################*######**
*####**##*****************###*******####**#********########****+++==--=--:::-------==--=*##########******#######################***
###########********#****#####*********##*=-=: .+***#*############*#*=--=-::-::::::..::-=*#########*****########################****
###################*******###***********+=++-  +***#*#########*########**+-+*+=--+*+-.:=*############**###########**#####*#********
###############*###*##****#*****##****##*==:::=****######################**###*++*##***############**#####***#####*#####**##**#****
#######***###***####****************####*==-::+*++****#################*+*###############################***********###**********+*
#########*##***###*******#*********####**+=-:-=+*******##############**=-**##############*+****#####**##***#######************++***
###########*******************#***##****:-==:  =***********#########**+=::=*############+++****************************************
########*******##********#***#**#****##*.-++:  =*************++*******+=::.-+**###*+++==-=***********++********+***++**************
########***########**************#**###*.-++:  =*********++++++*******+=-:::::::::::::-==***********************+*****+************
#####################**********####*##**.-+=:  +*********++++++****+++=--:.::---::..::--+*********************+************+*******
#####################**##***######**#++*.-==:  +#********++++++**+++++=-::::::---::::--=************+****************+**++********+
#######################***+++++***==+-=+.:==.  ==--+*********+*****++++=-::::::::-----=+*************++*#####**********************
######*################*****+++******+++.-==.  ---=+****************++=++=-::::::----=++*******###***++**#####*****************+***
##################################*####+.:==:  +##*++********##*****++**+=======-:---+*+**#######****++*****##*********************
################################****###+.:==: .+##*++***************++===----=++=---=+****#########**++*********+****#*************
################################**#####+.-- : .+##*+++*************+++=+==--::-+=-==+**********####**+======================+++****
#######################################+.-: . .+##*+*#*:#**********++===-:::::---=+******************++++++++==========---------=**
#######################################+.-= -::+**####=+##*******++++==--::::----:#*+++==+++++++++++++============+=============+**
#######################################*+***++=--+####==*********+++===-:::::--=-.*#*++=======+++==+++=====================----==+*
###############################**++********+=----+####==+*********++==--:::::-==.:+*#***+******+++++*+++***********+++++***+=+++=+*
##################*#####**************++========*#####*===********+++===----===- .-**#****************===========================+*
###################**************+++++++++=-. -*#######==--+********+++====---. ..-**##*********#####*********++++++++++=========+*
##################***#######*********++++======+*######+==---+***++===-=--=:.   ..=***#*************#*===========++==++++++=:-+++++
##################*#########*******++===============*###==----:-+++=====+:     ..:=***##*****##*#******++++++=====================+
###########################******++==--------------::-*#*==----:::-++*+:.     ...:+***###*****#####*****************+*****+-:-=++++
###########################****+++===============-=---*##+==---::::--......   ...-****#####**##############********++*#*+=--::=++++
###########################***+++++++++**+=====+***+*####*===---:-*#*-...... ...:=+***########################*****+++++==----=++++
****######################***++++*******++==---==+########+=====+###**-.........:+****#############################***++++++==+++++
****##*******############****++*******+++=-------==*######*===+*###****=........-+***##################################************
*#####*******###########************+++++===-------+#######+=+***##***+++......:=+++*###################################***********
************#############*********++++=+++++++======*######*++++*##*+=--==.....:==++*####################################****++++**
************#############*******++++++=+****++**+==+*######*++++*##**=----=:...-===+*####################################**+*******
***********###############*****++++********+=======*########****###***-:---=:.:-===+#####################################**+*######
***********###############*****++*********++=-----=*########***####****-::-----====*######################################***######
```

<div align="center">

# MIB — Man In Black

**Persistent memory curation and identity inference for AI agents.**

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)]()
[![Claude Code](https://img.shields.io/badge/Claude%20Code-hook--native-black.svg)]()
[![GitHub Copilot](https://img.shields.io/badge/GitHub%20Copilot-compatible-blue.svg)]()

*Agents don't get smarter by remembering more. They get smarter by remembering better.*

</div>

---

## What is MIB?

MIB is a **Truth Maintenance System** for agent memory.

It runs between sessions — not inside them. 
It takes everything an agent has ever observed about a user, decides what is still true, what has expired, and what has evolved into something more fundamental. 
What remains is a curated, typed, confidence-weighted DNA that gets injected back into context on the next session start.
**Imagine MIB like a garbage collector of your memories**

The pipeline:

```
Events → Knowledge → Patterns → Identity
   ↑          ↑          ↑           │
   └──────────┴──────────┴───────────┘
          (Identity filters new events)
```

MIB answers one question: *what is worth to remember?*  

---

## Where it fits

| Tool | Acts | Does |
|---|---|---|
| **Caveman** | Inside the session | Manages the active context window |
| **Headroom** | Every API call | Compresses tokens per request |
| **Ponytail** | Inside the session | Context window compression |
| ... | ... | ... |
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

The core operation. Runs automatically when the composite trigger score exceeds the threshold — or manually
It takes a disordered memory and transforms it to identity. Converts events and knowledge to a memory DNA.


### Confidence decay

Every entry has a type-specific decay rate.
Knowledge fades if not reinforced. Identity entries are permanent until explicitly removed or superseded. 
An entry reinforced in conversation gains confidence; one never mentioned again decays toward archival.

```
confidence(t) = confidence₀ · e^(-λ_type · Δt) + reinforcement_bonus
```

### Conflict detection

MIB detects contradictions between active entries using heuristic rules (negation markers, mutually exclusive technology groups). When two entries conflict, the lower-confidence one loses on the next Neuralyzation.

### ACR — Archive with Contextual Recovery

Nothing is permanently deleted. Every archived entry carries:
- A TTL (type-dependent, identity/value entries: never expire)
- Keyword `recall_triggers` for reactivation
- Full provenance of the original entry

At `SessionStart`, archived entries matching the session topic are surfaced back into context automatically.

### Adaptive calibration (mib learn)

After each session, MIB mines the transcript for correction patterns, stale references, and recall misses. It adjusts trigger weights, decay rates, and archival thresholds automatically — so the system gets more accurate over time.

### Control arm

Every 10th archival decision is held as `shadow_hold` — the entry is marked but not archived. After 5 sessions, MIB checks if it was referenced. If yes: the archival threshold was too aggressive. If no: it was correct. Thresholds adjust accordingly, with zero user impact.

---

## Benchmark results

Measured against naive append-only memory across synthetic scenarios:

| Metric | Without MIB | With MIB |
|---|---|---|
| Truth accuracy | from 30 to 90%% | **100%** |
| Expected agent corrections (coherence) | 80% | **64%** (-16%) |
| Contradiction reduction | unknown | **-20%%** |
| DNA size vs naive | baseline | **-60% entries** |

Agents with MIB takes around 60% less of informations in the context window, keeping high confidence and accuracy, **also reducing token costs**.
It reduces contradictions and keep high coherence in context

---

## Install

```bash
pip install mib-neuralyzer
```

Or from source:

```bash
git clone https://github.com/YOUR_USERNAME/mib
cd mib
pip install -e .
```

---

## Claude Code

MIB hooks natively into Claude Code's `SessionStart`, `Stop`, and `SessionEnd` events.

```bash
# In your project directory
mib install --hook claude-code
```

This writes to `.claude/settings.json`:

```json
{
  "hooks": {
    "SessionStart": [{ "type": "command", "command": "mib hook session-start" }],
    "Stop":         [{ "type": "command", "command": "mib hook stop", "async": true }],
    "SessionEnd":   [{ "type": "command", "command": "mib hook session-end" }]
  }
}
```

At `SessionStart`, MIB injects the active DNA into context as `<MIB_DNA>`. At `SessionEnd`, it extracts events, decays entries, sweeps for conflicts, and fires Neuralyzation if the trigger score exceeds the threshold.

Health and coherence are printed to the Claude Code status bar after every session:

```
MIB  H:84  C:91
```

---

## GitHub Copilot

```bash
# In your project directory
mib install --hook copilot
```

Writes the current DNA to `.github/copilot-instructions.md`. The file is automatically refreshed at the end of every Claude Code session if it exists — so Copilot always reads the latest curated context, not raw session notes.

---

## CLI reference

```bash
mib init                        # initialize DNA store for current user
mib status                      # health, coherence, trigger score
mib neuralyze                   # run Neuralyzation
mib neuralyze --explain         # preview without applying
mib diff                        # what changed in the last session
mib genome                      # compact DNA snapshot
mib why <entry-id>              # provenance of a specific entry

mib hook session-start          # called by Claude Code at session start
mib hook stop                   # called after each response (async)
mib hook session-end            # called at session end

mib install --hook claude-code  # install Claude Code hooks
mib install --hook copilot      # install Copilot context injection

mib serve --mcp                 # start as MCP server (requires mib[mcp])
```

## Memory health

Two live metrics exposed after every session:

```
MIB  H:84  C:91
     │     └── coherence (internal consistency)
     └──────── health (overall DNA quality)
```

**Health** drops when entries decay below threshold, stagnate at a promotion level too long, or accumulate conflicts.  
**Coherence** drops specifically when high-confidence entries contradict each other — the most dangerous state.

High health + low coherence = the agent is confident but wrong.


## License

MIT
