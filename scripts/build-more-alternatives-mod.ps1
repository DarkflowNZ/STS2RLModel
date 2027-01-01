param(
    [string]$Configuration = "Release",
    [string]$GameRoot = "",
    [string]$GodotExe = "",
    [switch]$SkipInstall,
    [switch]$SkipPck
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$hostRoot = Join-Path $repoRoot "host"
$modName = "MoreCardRewardAlternatives"
$modDir = Join-Path $hostRoot $modName
$csproj = Join-Path $modDir "$modName.csproj"
$configLower = $Configuration.ToLowerInvariant()
$buildOut = Join-Path $hostRoot "out/bin/$modName/$configLower"
$distDir = Join-Path $hostRoot "out/dist/$modName"

function Resolve-GodotExe {
    param([string]$ExplicitPath)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return $ExplicitPath
    }
    if (-not [string]::IsNullOrWhiteSpace($env:GODOT_BIN)) {
        return $env:GODOT_BIN
    }
    $cmd = Get-Command "Godot*" -CommandType Application -ErrorAction SilentlyContinue |
        Sort-Object @{ Expression = { if ($_.Name -like "*console*") { 0 } else { 1 } } }, Name |
        Select-Object -First 1
    if ($cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
        return $cmd.Source
    }
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Microsoft/WinGet/Links/Godot*.exe"),
        (Join-Path $env:LOCALAPPDATA "Microsoft/WinGet/Packages/GodotEngine.GodotEngine_Microsoft.Winget.Source_8wekyb3d8bbwe/Godot*.exe"),
        (Join-Path ${env:ProgramFiles} "Godot*/Godot*.exe")
    )
    foreach ($pattern in $candidates) {
        $matches = @(Get-ChildItem -Path $pattern -File -ErrorAction SilentlyContinue | Sort-Object FullName)
        if ($matches.Count -gt 0) {
            return $matches[0].FullName
        }
    }
    return $null
}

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

Write-Host "[$modName] Building $csproj ($Configuration)..."
dotnet build $csproj -c $Configuration -m:1 --disable-build-servers | Out-Host
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$builtDll = Join-Path $buildOut "$modName.dll"
if (-not (Test-Path -LiteralPath $builtDll)) {
    throw "Expected output not found: $builtDll"
}

New-Item -ItemType Directory -Force -Path $distDir | Out-Null
Copy-Item -Force $builtDll (Join-Path $distDir "$modName.dll")

$modManifestSrc = Join-Path $modDir "mod_manifest.json"
Copy-Item -Force $modManifestSrc (Join-Path $distDir "$modName.json")

if (-not $SkipPck) {
    $resolvedGodot = Resolve-GodotExe -ExplicitPath $GodotExe
    if ($resolvedGodot -and (Test-Path -LiteralPath $resolvedGodot)) {
        $pckOut = Join-Path $distDir "$modName.pck"
        $builderDir = Join-Path $hostRoot "SpireNetMod/pck_builder"
        $builderScript = Join-Path $builderDir "build_pck.gd"
        $godotLog = Join-Path $hostRoot "out/godot-pck-$modName.log"
        Write-Host "[$modName] Packing $modName.pck using $resolvedGodot..."
        & $resolvedGodot --headless --log-file $godotLog --path $builderDir --script $builderScript -- $modManifestSrc $pckOut | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Godot PCK packing failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Write-Warning "[$modName] Godot executable not found; skipped $modName.pck."
    }
}

if (-not $SkipInstall) {
    $resolvedGameRoot = Resolve-GameRoot -ExplicitRoot $GameRoot
    if ([string]::IsNullOrWhiteSpace($resolvedGameRoot) -or -not (Test-Path -LiteralPath $resolvedGameRoot)) {
        throw "Slay the Spire 2 install not found. Pass -GameRoot <path> or use -SkipInstall."
    }
    $modsRoot = Join-Path $resolvedGameRoot "mods"
    $installDir = Join-Path $modsRoot $modName
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $distDir "*") $installDir
    Write-Host "[$modName] Installed to $installDir"
}

Write-Host "[$modName] Staged distribution: $distDir"
