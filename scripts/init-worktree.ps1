[CmdletBinding()]
param(
    [string]$SourceRepo = "",
    [switch]$Help
)

if ($Help) {
    Write-Host "Usage: scripts/init-worktree.ps1 [-SourceRepo <path-to-main-repo>]"
    Write-Host "Links gitignored host/game, host/publicized, and host/vocab/catalog.json into a git worktree so host/ builds cleanly."
    exit 0
}

$ErrorActionPreference = "Stop"
$targetRepo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ([string]::IsNullOrWhiteSpace($SourceRepo)) {
    $commonDir = (& git -C $targetRepo rev-parse --git-common-dir 2>$null)
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($commonDir)) {
        throw "Could not determine main repository path. Pass -SourceRepo explicitly."
    }
    $resolvedCommon = if ([System.IO.Path]::IsPathRooted($commonDir)) {
        (Resolve-Path $commonDir).Path
    }
    else {
        (Resolve-Path (Join-Path $targetRepo $commonDir)).Path
    }
    $SourceRepo = Split-Path -Parent $resolvedCommon
}

$SourceRepo = (Resolve-Path $SourceRepo).Path
if ($SourceRepo -eq $targetRepo) {
    Write-Host "[init-worktree] Target is already the main repository ($targetRepo); nothing to link."
    exit 0
}

foreach ($relDir in @("host/game", "host/publicized")) {
    $src = Join-Path $SourceRepo $relDir
    $dst = Join-Path $targetRepo $relDir
    if (-not (Test-Path -LiteralPath $src)) {
        Write-Warning "[init-worktree] Source missing, skipped: $src"
        continue
    }
    if (Test-Path -LiteralPath $dst) {
        Write-Host "[init-worktree] Already exists, skipped: $dst"
        continue
    }
    New-Item -ItemType Junction -Path $dst -Target $src | Out-Null
    Write-Host "[init-worktree] Linked $dst -> $src"
}

$srcCatalog = Join-Path $SourceRepo "host/vocab/catalog.json"
$dstCatalog = Join-Path $targetRepo "host/vocab/catalog.json"
if ((Test-Path -LiteralPath $srcCatalog) -and (-not (Test-Path -LiteralPath $dstCatalog))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dstCatalog) | Out-Null
    Copy-Item -Force -LiteralPath $srcCatalog -Destination $dstCatalog
    Write-Host "[init-worktree] Copied $dstCatalog"
}
