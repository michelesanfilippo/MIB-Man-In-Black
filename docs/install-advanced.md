# Advanced installation

## From PyPI

```bash
pip install mib-neuralyzer
mib setup
```

## Provider extras

The default `pip install mib-neuralyzer` is **local-only** — no cloud SDK is
pulled in. Opt into a provider when you install:

```bash
pip install "mib-neuralyzer[anthropic]"   # Anthropic API or Bedrock-compatible gateway
pip install "mib-neuralyzer[ollama]"      # Local Ollama (uses stdlib urllib, no extra deps)
pip install "mib-neuralyzer[all]"         # Anthropic + sentence-transformers + MCP
```

## Windows PATH fix

After `pip install`, Python scripts are installed to a `Scripts` directory
that may not be on your PATH.

```powershell
# Option 1 — add Scripts to PATH for this session
$env:PATH += ";$((python -c 'import sys; print(sys.prefix)'))\Scripts"

# Option 2 — use python -m mib as a drop-in for all mib commands
python -m mib setup
python -m mib status
```

The `mib setup` wizard also detects this and prints the correct command for
your machine.

## Corporate / Bedrock gateway

If you use a corporate Anthropic-compatible HTTP gateway (AWS Bedrock wrapper,
etc.), configure it after setup:

```bash
mib config set provider bedrock-gateway
```

You will be prompted for the gateway base URL and bearer token. Alternatively,
set the environment variables directly:

```bash
export ANTHROPIC_BEDROCK_BASE_URL="https://your-gateway.example.com"
export AWS_BEARER_TOKEN_BEDROCK="your-token"
```

## Install from source

```bash
git clone https://github.com/michelesanfilippo/MIB-Man-In-Black.git
cd MIB-Man-In-Black
pip install -e .
mib setup
```

## Verify

Start a Claude Code session and look for `<MIB_DNA>` in the system context,
and `MIB  H:xx  C:xx` after the session ends.
