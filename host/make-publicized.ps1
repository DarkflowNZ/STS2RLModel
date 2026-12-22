# Regenerates host\publicized\sts2.dll (compile-time reference only) from the pinned host\game\sts2.dll.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
dotnet run --project "$here\tools\Publicizer\Publicizer.csproj" -c Release -- `
  "$here\game\sts2.dll" "$here\publicized\sts2.dll" `
  --expect-sha256 3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5
if ($LASTEXITCODE -ne 0) { throw "Publicizer failed with exit code $LASTEXITCODE" }
