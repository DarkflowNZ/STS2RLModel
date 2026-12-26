param(
    [int]$Port = 8765,
    [string]$BindHost = "127.0.0.1",
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PyDir = Join-Path $RepoRoot "py"

$ArgsList = @("-B", "-m", "spire.web_dashboard", "--host", $BindHost, "--port", "$Port", "--repo", "$RepoRoot")
if (-not $NoOpen) {
    $ArgsList += "--open"
}

Write-Host "Starting SpireNet Training Dashboard on http://${BindHost}:${Port} ..."
Push-Location $PyDir
try {
    & python @ArgsList
} finally {
    Pop-Location
}
