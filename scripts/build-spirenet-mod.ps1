param(
    [string]$Configuration = "Release",
    [string]$GameRoot = "",
    [string]$GodotExe = "",
    [string]$ModelManifestPath = "",
    [switch]$SkipInstall,
    [switch]$SkipPck
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$hostRoot = Join-Path $repoRoot "host"
$modDir = Join-Path $hostRoot "SpireNetMod"
$csproj = Join-Path $modDir "SpireNetMod.csproj"
$loaderCsproj = Join-Path $hostRoot "SpireNetMod.Loader/SpireNetMod.Loader.csproj"
$configLower = $Configuration.ToLowerInvariant()
$buildOut = Join-Path $hostRoot "out/bin/SpireNetMod/$configLower"
$loaderBuildOut = Join-Path $hostRoot "out/bin/SpireNetMod.Loader/$configLower"
$distDir = Join-Path $hostRoot "out/dist/SpireNetMod"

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

Write-Host "[build-spirenet-mod] Building $csproj ($Configuration)..."
dotnet build $csproj -c $Configuration --no-restore -m:1 --disable-build-servers | Out-Host
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

Write-Host "[build-spirenet-mod] Building $loaderCsproj ($Configuration)..."
dotnet build $loaderCsproj -c $Configuration --no-restore -m:1 --disable-build-servers | Out-Host
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed for loader with exit code $LASTEXITCODE"
}

if (-not (Test-Path -LiteralPath (Join-Path $loaderBuildOut "SpireNetMod.dll"))) {
    throw "Expected loader output not found: $loaderBuildOut/SpireNetMod.dll"
}

if (-not (Test-Path -LiteralPath (Join-Path $buildOut "SpireNetMod.Impl.dll"))) {
    throw "Expected output not found: $buildOut/SpireNetMod.Impl.dll"
}

New-Item -ItemType Directory -Force -Path $distDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $distDir "vocab") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $distDir "models") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $distDir "runtimes/win-x64/native") | Out-Null

Copy-Item -Force (Join-Path $loaderBuildOut "SpireNetMod.dll") (Join-Path $distDir "SpireNetMod.dll")

$requiredDlls = @(
    "SpireNetMod.Impl.dll",
    "SpireNetMod.Core.dll",
    "SpireHost.Core.dll",
    "SpireHost.Driver.dll",
    "SpireHost.Driver.Combat.dll",
    "SpireHost.Obs.dll",
    "Microsoft.ML.OnnxRuntime.dll",
    "System.Numerics.Tensors.dll"
)
foreach ($dll in $requiredDlls) {
    $src = Join-Path $buildOut $dll
    if (-not (Test-Path -LiteralPath $src)) {
        throw "Required DLL missing from build output: $src"
    }
    Copy-Item -Force $src (Join-Path $distDir $dll)
}

$nativeOrt = Join-Path $buildOut "runtimes/win-x64/native/onnxruntime.dll"
if (-not (Test-Path -LiteralPath $nativeOrt)) {
    throw "Native onnxruntime.dll missing from build output: $nativeOrt"
}
Copy-Item -Force $nativeOrt (Join-Path $distDir "runtimes/win-x64/native/onnxruntime.dll")

$vocabSrcDir = Join-Path $hostRoot "vocab"
Copy-Item -Force (Join-Path $vocabSrcDir "vocab.json") (Join-Path $distDir "vocab/vocab.json")
Copy-Item -Force (Join-Path $vocabSrcDir "catalog.json") (Join-Path $distDir "vocab/catalog.json")
$removalSrc = Join-Path $repoRoot "py/configs/removal-ratings-v01111.json"
if (Test-Path -LiteralPath $removalSrc) {
    Copy-Item -Force $removalSrc (Join-Path $distDir "vocab/removal-ratings-v01111.json")
}

$bundledModel = $false
if (-not [string]::IsNullOrWhiteSpace($ModelManifestPath)) {
    if (-not (Test-Path -LiteralPath $ModelManifestPath)) {
        throw "ModelManifestPath not found: $ModelManifestPath"
    }
    $manifestItem = Get-Item -LiteralPath $ModelManifestPath
    $manifestDir = $manifestItem.DirectoryName
    $manifestJson = Get-Content -LiteralPath $manifestItem.FullName -Raw | ConvertFrom-Json
    $onnxPath = $null
    if ($manifestJson.onnx_file) {
        $candidateOnnx = Join-Path $manifestDir ([string]$manifestJson.onnx_file)
        if (Test-Path -LiteralPath $candidateOnnx) {
            $onnxPath = $candidateOnnx
        }
    }
    if (-not $onnxPath) {
        $stem = $manifestItem.Name -replace '\.manifest\.json$', ''
        $siblingOnnx = Join-Path $manifestDir "$stem.onnx"
        if (Test-Path -LiteralPath $siblingOnnx) {
            $onnxPath = $siblingOnnx
        }
    }
    if (-not $onnxPath) {
        throw "Matching .onnx file not found for manifest: $ModelManifestPath"
    }
    Copy-Item -Force $onnxPath (Join-Path $distDir "models/$(Split-Path -Leaf $onnxPath)")
    Copy-Item -Force $manifestItem.FullName (Join-Path $distDir "models/$($manifestItem.Name)")
    $bundledModel = $true
}
else {
    $onnxDir = Join-Path $repoRoot "runs/coop-multichar-v3-moe8/onnx"
    if (Test-Path -LiteralPath $onnxDir) {
        $manifests = @(Get-ChildItem -Path $onnxDir -Filter "*.manifest.json" -File | Sort-Object LastWriteTimeUtc -Descending)
        foreach ($m in $manifests) {
            $manifestJson = Get-Content -LiteralPath $m.FullName -Raw | ConvertFrom-Json
            $onnxPath = $null
            if ($manifestJson.onnx_file) {
                $candidateOnnx = Join-Path $onnxDir ([string]$manifestJson.onnx_file)
                if (Test-Path -LiteralPath $candidateOnnx) {
                    $onnxPath = $candidateOnnx
                }
            }
            if (-not $onnxPath) {
                $stem = $m.Name -replace '\.manifest\.json$', ''
                $siblingOnnx = Join-Path $onnxDir "$stem.onnx"
                if (Test-Path -LiteralPath $siblingOnnx) {
                    $onnxPath = $siblingOnnx
                }
            }
            if ($onnxPath) {
                Copy-Item -Force $onnxPath (Join-Path $distDir "models/$(Split-Path -Leaf $onnxPath)")
                Copy-Item -Force $m.FullName (Join-Path $distDir "models/$($m.Name)")
                $bundledModel = $true
                break
            }
        }
    }
}
if (-not $bundledModel) {
    Write-Warning "[build-spirenet-mod] No ONNX model + manifest found; models/ left empty."
}

$modManifestSrc = Join-Path $modDir "mod_manifest.json"
Copy-Item -Force $modManifestSrc (Join-Path $distDir "SpireNetMod.json")
foreach ($staleManifest in @("mod_manifest.json", "mod_id.json")) {
    $stalePath = Join-Path $distDir $staleManifest
    if (Test-Path -LiteralPath $stalePath) {
        Remove-Item -Force -LiteralPath $stalePath
    }
}

if (-not $SkipPck) {
    $resolvedGodot = Resolve-GodotExe -ExplicitPath $GodotExe
    if ($resolvedGodot -and (Test-Path -LiteralPath $resolvedGodot)) {
        $pckOut = Join-Path $distDir "SpireNetMod.pck"
        $builderDir = Join-Path $modDir "pck_builder"
        $builderScript = Join-Path $builderDir "build_pck.gd"
        $godotLog = Join-Path $hostRoot "out/godot-pck.log"
        Write-Host "[build-spirenet-mod] Packing SpireNetMod.pck using $resolvedGodot..."
        & $resolvedGodot --headless --log-file $godotLog --path $builderDir --script $builderScript -- $modManifestSrc $pckOut | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Godot PCK packing failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Write-Warning "[build-spirenet-mod] Godot executable not found; skipped SpireNetMod.pck."
    }
}

if (-not $SkipInstall) {
    $resolvedGameRoot = Resolve-GameRoot -ExplicitRoot $GameRoot
    if ([string]::IsNullOrWhiteSpace($resolvedGameRoot) -or -not (Test-Path -LiteralPath $resolvedGameRoot)) {
        throw "Slay the Spire 2 install not found. Pass -GameRoot <path> or use -SkipInstall."
    }
    $modsRoot = Join-Path $resolvedGameRoot "mods"
    $installDir = Join-Path $modsRoot "SpireNetMod"
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $distDir "*") $installDir
    $stalePaths = @(
        (Join-Path $modsRoot "SpireNetMod.dll"),
        (Join-Path $modsRoot "SpireNetMod.pck"),
        (Join-Path $installDir "mod_id.json"),
        (Join-Path $installDir "mod_manifest.json")
    )
    foreach ($stale in $stalePaths) {
        if (Test-Path -LiteralPath $stale) {
            Remove-Item -Force -LiteralPath $stale
        }
    }
    Write-Host "[build-spirenet-mod] Installed to $installDir"
}

Write-Host "[build-spirenet-mod] Staged distribution: $distDir"
