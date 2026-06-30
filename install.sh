#!/bin/sh
# MIB one-liner installer for macOS and Linux
# Usage: curl -fsSL https://raw.githubusercontent.com/michelesanfilippo/MIB-Man-In-Black/main/install.sh | sh

set -e

# ── Python check ──────────────────────────────────────────────────────────────
PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
        version=$("$candidate" -c "import sys; print(sys.version_info.minor + sys.version_info.major * 100)")
        if [ "$version" -ge 311 ]; then
            PYTHON="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON" ]; then
    echo "Error: Python 3.11+ is required but was not found."
    echo "Install it from https://python.org and re-run this script."
    exit 1
fi

# ── pip check ─────────────────────────────────────────────────────────────────
PIP=""
if command -v pip3 >/dev/null 2>&1; then
    PIP="pip3"
elif command -v pip >/dev/null 2>&1; then
    PIP="pip"
else
    PIP="$PYTHON -m pip"
fi

# ── Install ───────────────────────────────────────────────────────────────────
echo "Installing MIB..."
$PIP install mib-neuralyzer --quiet

# ── PATH check ────────────────────────────────────────────────────────────────
if ! command -v mib >/dev/null 2>&1; then
    USER_BIN=$($PYTHON -c "import site, os; dirs = site.getusersitepackages(); print(os.path.join(os.path.dirname(dirs), 'bin'))" 2>/dev/null || echo "")
    echo ""
    echo "Warning: 'mib' was not found on your PATH."
    if [ -n "$USER_BIN" ]; then
        echo "Add this to your shell profile (~/.bashrc, ~/.zshrc, etc.):"
        echo "  export PATH=\"\$PATH:$USER_BIN\""
        echo ""
        echo "Then restart your terminal, or run:"
        echo "  export PATH=\"\$PATH:$USER_BIN\" && mib setup"
    else
        echo "Try: python -m mib setup"
    fi
    exit 0
fi

# ── Setup ─────────────────────────────────────────────────────────────────────
echo "Running setup..."
mib setup

echo ""
echo "Done. MIB is active."
