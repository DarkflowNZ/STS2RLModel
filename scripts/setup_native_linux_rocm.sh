#!/usr/bin/env bash
set -euo pipefail

# Native Linux (Ubuntu + ROCm /dev/kfd) preflight check for SpireNet coop-multichar-v3-moe8.
# Designed for post-RMA dual-boot on the second NVMe SSD (no WSL2 ROCDXG / SPIRE_GPU_LOCK needed).

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${PY_BIN:-python3}"
CFG="$REPO/py/configs/runs/coop_multichar_v3_moe8_linux.json"
HOST_DLL="$REPO/host/out/bin/SpireHost/release/SpireHost.dll"

echo "=== SpireNet Native Linux ROCm Preflight ==="
echo "Repo:   $REPO"
echo "Config: $CFG"

if grep -qi microsoft /proc/version 2>/dev/null; then
    echo "WARN: Running inside WSL2. Use run_phase2_watchdog.sh with SPIRE_GPU_LOCK=1 on WSL2."
else
    echo "OK:   Native Linux kernel ($(uname -r))"
fi

if [ -e /dev/kfd ]; then
    echo "OK:   /dev/kfd present (native AMD KFD compute)"
else
    echo "MISS: /dev/kfd not found (install ROCm kernel driver + add user to render/video groups)"
fi

echo "CPU threads: $(nproc)"
free -h | sed -n '1,2p'

if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true
else
    echo "MISS: rocm-smi not on PATH"
fi

if command -v dotnet >/dev/null 2>&1; then
    echo "OK:   dotnet $(dotnet --version)"
else
    echo "MISS: dotnet not on PATH (.NET 9 runtime required for SpireHost)"
fi

if [ -f "$HOST_DLL" ]; then
    echo "OK:   SpireHost.dll found"
else
    echo "MISS: SpireHost.dll missing at $HOST_DLL"
fi

"$PY_BIN" -c "
import torch
print('torch:', torch.__version__, '| cuda_avail:', torch.cuda.is_available(), '| hip:', getattr(torch.version, 'hip', None))
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0), '| mem_gb:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"

cat <<EOF

=== Launch Command (Native Linux — no SPIRE_GPU_LOCK required) ===
cd "$REPO/py"
rm -f "$REPO/runs/coop-multichar-v3-moe8-linux/STOP"
MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 \\
  "$PY_BIN" -B -u -m spire.train --config configs/runs/coop_multichar_v3_moe8_linux.json --resume

# Optional adaptive curriculum loop:
"$PY_BIN" -B scripts/coop_curriculum.py --run coop-multichar-v3-moe8-linux --interval 1200
EOF
