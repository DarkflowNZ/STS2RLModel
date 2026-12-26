param(
    [int]$Port = 8787,
    [double]$WatchInterval = 60.0,
    [string]$UnifiedCheckpoint = "/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/ckpt/latest.pt",
    [switch]$UnifiedOnly
)

$repoWsl = "/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel"
$pyWsl = "/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python"
$argsList = @(
    "$repoWsl/py/scripts/spirenet_sidecar.py",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--device", "cpu",
    "--threads", "1",
    "--watch-interval", "$WatchInterval",
    "--unified", "$UnifiedCheckpoint"
)

if (-not $UnifiedOnly) {
    $specPairs = @(
        "IRONCLAD=$repoWsl/checkpoints/v01111/IRONCLAD-S49-v41954-ema.pt",
        "SILENT=$repoWsl/checkpoints/v01111/SILENT-S35v3-v133333-ema.pt",
        "DEFECT=$repoWsl/checkpoints/v01111/DEFECT-S48-v31332-ema.pt",
        "REGENT=$repoWsl/checkpoints/v01111/REGENT-S58-v8515-ema.pt",
        "NECROBINDER=$repoWsl/checkpoints/v01111/NECROBINDER-S50-v43692-ema.pt"
    )
    $existing = @()
    foreach ($pair in $specPairs) {
        $wslPath = ($pair -split "=", 2)[1]
        $winPath = $wslPath -replace "^/mnt/c/", "C:\" -replace "/", "\"
        if (Test-Path -LiteralPath $winPath) {
            $existing += $pair
        }
    }
    if ($existing.Count -gt 0) {
        $argsList += "--per-char"
        $argsList += $existing
    }
}

$cmd = "HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' exec $pyWsl -B -u " + ($argsList -join " ")
wsl -e bash -lc $cmd
