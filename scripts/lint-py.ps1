[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$Fix,
    [switch]$Help,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Targets = @()
)

if ($Help -or ($Targets.Count -eq 1 -and ($Targets[0] -eq "--help" -or $Targets[0] -eq "-h"))) {
    Write-Host "Usage: scripts/lint-py.ps1 [-Fix] [file_or_dir ...]"
    Write-Host "Runs standalone ruff inside WSL2 using py/pyproject.toml (defaults to spire/ tests/)."
    Write-Host "Examples:"
    Write-Host "  powershell -File scripts/lint-py.ps1 py/spire/host.py py/tests/test_phase6_configs.py"
    Write-Host "  powershell -File scripts/lint-py.ps1 -Fix py/spire/host.py"
    exit 0
}

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$rest = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$rest"

$ruffParts = New-Object System.Collections.Generic.List[string]
$ruffParts.Add("check")
if ($Fix) {
    $ruffParts.Add("--fix")
}
if ($Targets.Count -eq 0) {
    $ruffParts.Add("spire")
    $ruffParts.Add("tests")
}
else {
    foreach ($arg in $Targets) {
        $normalized = $arg.Replace("\", "/")
        if ($normalized.StartsWith("py/")) {
            $normalized = $normalized.Substring(3)
        }
        $escaped = $normalized.Replace("'", "'""'""'")
        $ruffParts.Add("'$escaped'")
    }
}

$ruffArgsStr = ($ruffParts -join " ")
$bashCmd = "export PATH=`"`$HOME/.local/bin:`$PATH`" && cd '$wslRepo/py' && ruff $ruffArgsStr"
& wsl -e bash -lc $bashCmd
exit $LASTEXITCODE
