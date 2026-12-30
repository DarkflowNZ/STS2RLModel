[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Marker = "",
    [string]$Keyword = "",
    [switch]$VerboseOutput,
    [switch]$Help,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Targets = @()
)

if ($Help -or ($Targets.Count -eq 1 -and ($Targets[0] -eq "--help" -or $Targets[0] -eq "-h"))) {
    Write-Host "Usage: scripts/test-py.ps1 [-Marker <expr>] [-Keyword <expr>] [-VerboseOutput] [pytest args / test paths...]"
    Write-Host "Runs pytest inside WSL2 using the ROCm Python environment with working directory set to py/."
    Write-Host "Examples:"
    Write-Host "  powershell -File scripts/test-py.ps1 tests/test_phase6_configs.py"
    Write-Host "  powershell -File scripts/test-py.ps1 -Marker 'not gpu' -Keyword config"
    exit 0
}

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$rest = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$rest"
$rocmPy = if ($env:SPIRE_ROCM_PYTHON) { $env:SPIRE_ROCM_PYTHON } else { "/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python" }

$pytestParts = New-Object System.Collections.Generic.List[string]
if ($VerboseOutput) {
    $pytestParts.Add("-v")
}
else {
    $pytestParts.Add("-q")
}
if (-not [string]::IsNullOrWhiteSpace($Marker)) {
    $escaped = $Marker.Replace("'", "'""'""'")
    $pytestParts.Add("-m '$escaped'")
}
if (-not [string]::IsNullOrWhiteSpace($Keyword)) {
    $escaped = $Keyword.Replace("'", "'""'""'")
    $pytestParts.Add("-k '$escaped'")
}
foreach ($arg in $Targets) {
    $normalized = $arg.Replace("\", "/")
    if ($normalized.StartsWith("py/")) {
        $normalized = $normalized.Substring(3)
    }
    $escaped = $normalized.Replace("'", "'""'""'")
    $pytestParts.Add("'$escaped'")
}

$pytestArgsStr = ($pytestParts -join " ")
$bashCmd = "cd '$wslRepo/py' && OMP_NUM_THREADS=`${OMP_NUM_THREADS:-4} '$rocmPy' -m pytest $pytestArgsStr"
& wsl -e bash -lc $bashCmd
exit $LASTEXITCODE
