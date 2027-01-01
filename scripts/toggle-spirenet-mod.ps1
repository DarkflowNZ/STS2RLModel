param(
    [ValidateSet("toggle", "on", "off", "status")]
    [string]$Action = "toggle",
    [string]$GameRoot = ""
)

$ErrorActionPreference = "Stop"

function Resolve-GameRoot {
    param([string]$ExplicitRoot)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitRoot)) {
        return $ExplicitRoot
    }
    $candidates = @(
        "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2",
        "C:\Program Files\Steam\steamapps\common\Slay the Spire 2",
        "D:\SteamLibrary\steamapps\common\Slay the Spire 2",
        "E:\SteamLibrary\steamapps\common\Slay the Spire 2"
    )
    $vdfPath = "C:\Program Files (x86)\Steam\steamapps\libraryfolders.vdf"
    if (Test-Path -LiteralPath $vdfPath) {
        $lines = Get-Content -LiteralPath $vdfPath -ErrorAction SilentlyContinue
        foreach ($line in $lines) {
            if ($line -match '"path"\s+"([^"]+)"') {
                $lib = $Matches[1] -replace '\\\\', '\'
                $candidates += (Join-Path $lib "steamapps\common\Slay the Spire 2")
            }
        }
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return $null
}

$resolvedGameRoot = Resolve-GameRoot -ExplicitRoot $GameRoot
if ([string]::IsNullOrWhiteSpace($resolvedGameRoot) -or -not (Test-Path -LiteralPath $resolvedGameRoot)) {
    throw "Slay the Spire 2 install not found. Pass -GameRoot <path>."
}

$modsDir = Join-Path $resolvedGameRoot "mods"
$disabledRoot = Join-Path $resolvedGameRoot "mods_disabled"
$enabledPath = Join-Path $modsDir "SpireNetMod"
$disabledPath = Join-Path $disabledRoot "SpireNetMod"
$legacyDisabledPath = Join-Path $resolvedGameRoot "SpireNetMod"

$isEnabled = Test-Path -LiteralPath $enabledPath
$isDisabled = Test-Path -LiteralPath $disabledPath
$isLegacyDisabled = Test-Path -LiteralPath $legacyDisabledPath

if ($Action -eq "status") {
    if ($isEnabled -and ($isDisabled -or $isLegacyDisabled)) {
        Write-Warning "[toggle-spirenet-mod] Both enabled and disabled copies exist."
        Write-Host "  Enabled:  $enabledPath"
        if ($isDisabled) { Write-Host "  Disabled: $disabledPath" }
        if ($isLegacyDisabled) { Write-Host "  Legacy:   $legacyDisabledPath" }
    } elseif ($isEnabled) {
        Write-Host "[toggle-spirenet-mod] Status: ENABLED ($enabledPath)"
    } elseif ($isDisabled) {
        Write-Host "[toggle-spirenet-mod] Status: DISABLED ($disabledPath)"
    } elseif ($isLegacyDisabled) {
        Write-Host "[toggle-spirenet-mod] Status: DISABLED ($legacyDisabledPath)"
    } else {
        Write-Host "[toggle-spirenet-mod] Status: NOT INSTALLED"
    }
    return
}

if ($isEnabled -and ($isDisabled -or $isLegacyDisabled)) {
    throw "Both enabled and disabled copies of SpireNetMod exist. Remove the extra copy before toggling."
}

if (-not $isEnabled -and -not $isDisabled -and -not $isLegacyDisabled) {
    throw "SpireNetMod not found in $modsDir, $disabledRoot, or $resolvedGameRoot. Run scripts/build-spirenet-mod.ps1 first."
}

$target = switch ($Action) {
    "toggle" { if ($isEnabled) { "off" } else { "on" } }
    default { $Action }
}

if ($target -eq "on" -and $isEnabled) {
    Write-Host "[toggle-spirenet-mod] Already ENABLED ($enabledPath)"
    return
}

if ($target -eq "off" -and -not $isEnabled) {
    $where = if ($isDisabled) { $disabledPath } else { $legacyDisabledPath }
    Write-Host "[toggle-spirenet-mod] Already DISABLED ($where)"
    return
}

$running = Get-Process -Name "SlayTheSpire2" -ErrorAction SilentlyContinue
if ($running) {
    throw "SlayTheSpire2 is currently running. Close the game before toggling SpireNetMod."
}

if ($target -eq "on") {
    $sourcePath = if ($isDisabled) { $disabledPath } else { $legacyDisabledPath }
    New-Item -ItemType Directory -Force -Path $modsDir | Out-Null
    Move-Item -LiteralPath $sourcePath -Destination $enabledPath
    Write-Host "[toggle-spirenet-mod] ENABLED -> $enabledPath"
} else {
    New-Item -ItemType Directory -Force -Path $disabledRoot | Out-Null
    Move-Item -LiteralPath $enabledPath -Destination $disabledPath
    Write-Host "[toggle-spirenet-mod] DISABLED -> $disabledPath"
}
