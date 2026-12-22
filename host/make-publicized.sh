#!/usr/bin/env bash
# Regenerates host/publicized/sts2.dll (compile-time reference only) from the pinned host/game/sts2.dll.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dotnet run --project "$here/tools/Publicizer/Publicizer.csproj" -c Release -- \
  "$here/game/sts2.dll" "$here/publicized/sts2.dll" \
  --expect-sha256 3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5
