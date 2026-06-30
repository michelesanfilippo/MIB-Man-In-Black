# MIB one-liner installer for Windows (PowerShell 7+)
# Usage: iwr https://raw.githubusercontent.com/michelesanfilippo/MIB-Man-In-Black/main/install.ps1 | iex
#Requires -Version 5.1

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ── Python check ──────────────────────────────────────────────────────────────
$python = $null
foreach ($candidate in @('python', 'python3', 'py')) {
    try {
        $ver = & $candidate -c "import sys; print(sys.version_info.major * 100 + sys.version_info.minor)" 2>$null
        if ($ver -ge 311) { $python = $candidate; break }
    } catch {}
}

if (-not $python) {
    Write-Error "Python 3.11+ is required but was not found. Install it from https://python.org and re-run this script."
    exit 1
}

# ── Install ───────────────────────────────────────────────────────────────────
Write-Host "Installing MIB..."
& $python -m pip install mib-neuralyzer --quiet

# ── PATH check ────────────────────────────────────────────────────────────────
$scriptsDir = & $python -c "import sys; from pathlib import Path; print(Path(sys.executable).parent / 'Scripts')"
$mibExe = Join-Path $scriptsDir 'mib.exe'

if (-not (Get-Command mib -ErrorAction SilentlyContinue)) {
    if (Test-Path $mibExe) {
        $env:PATH += ";$scriptsDir"
        Write-Host ""
        Write-Host "Note: '$scriptsDir' was not on PATH — added for this session."
        Write-Host "To make it permanent, add it via System Properties -> Environment Variables,"
        Write-Host "or append this line to your PowerShell profile (`$PROFILE):"
        Write-Host "  `$env:PATH += `";$scriptsDir`""
    } else {
        Write-Host ""
        Write-Host "Warning: 'mib' was not found after install. Try: $python -m mib setup"
        exit 0
    }
}

# ── Setup ─────────────────────────────────────────────────────────────────────
Write-Host "Running setup..."
mib setup

Write-Host ""
Write-Host "Done. MIB is active."
