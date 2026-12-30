param(
    [ValidateSet("status", "start", "stop", "help")]
    [string]$Action = "status",
    [string]$Run = "coop-multichar-v3-moe8",
    [switch]$Help
)

if ($Help -or $Action -eq "help") {
    Write-Host "Usage: scripts/train-ctl.ps1 [-Action status|start|stop] [-Run <run-name>]"
    Write-Host "Controls or inspects the active WSL2 training run (default: coop-multichar-v3-moe8)."
    exit 0
}

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$rest = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$rest"

switch ($Action) {
    "status" {
        $cmd = "python3 '$wslRepo/py/scripts/watch_training.py' --run '$Run' --once"
        & wsl -e bash -lc $cmd
        exit $LASTEXITCODE
    }
    "stop" {
        $cmd = "touch '$wslRepo/runs/$Run/STOP'"
        & wsl -e bash -lc $cmd
        exit $LASTEXITCODE
    }
    "start" {
        $cmd = "rm -f '$wslRepo/runs/$Run/STOP' && chmod +x '$wslRepo/py/scripts/run_phase2_watchdog.sh' && exec bash '$wslRepo/py/scripts/run_phase2_watchdog.sh'"
        & wsl -e bash -lc $cmd
        exit $LASTEXITCODE
    }
}
