param(
    [string]$Configuration = "Release",
    [string]$Filter = "",
    [switch]$Restore,
    [switch]$Help
)

if ($Help) {
    Write-Host "Usage: scripts/test-mod.ps1 [-Configuration Release|Debug] [-Filter <expr>] [-Restore]"
    Write-Host "Runs the offline SpireNetMod.Tests xUnit suite with minimal output."
    exit 0
}

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$csproj = Join-Path $repoRoot "host/SpireNetMod.Tests/SpireNetMod.Tests.csproj"

$dotnetArgs = @(
    "test",
    $csproj,
    "-c", $Configuration,
    "-m:1",
    "--disable-build-servers",
    "--verbosity", "minimal"
)
if (-not $Restore) {
    $dotnetArgs += "--no-restore"
}
if (-not [string]::IsNullOrWhiteSpace($Filter)) {
    $dotnetArgs += @("--filter", $Filter)
}

& dotnet @dotnetArgs
exit $LASTEXITCODE
