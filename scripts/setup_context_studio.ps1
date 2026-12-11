param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    docker info --format '{{.ServerVersion}}'
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and wait for its engine, then rerun this script.' }
    $composeArgs = @('compose', '-f', 'docker-compose.yml')
    if (-not $Cpu) { $composeArgs += @('-f', 'docker-compose.gpu.yml') }
    & docker @composeArgs build worker
    if ($LASTEXITCODE -ne 0) { throw 'Worker build failed.' }
    foreach ($group in @('scene','context','spatial')) {
        & docker @composeArgs run --rm --no-deps -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_XET=1 -e HF_HUB_DOWNLOAD_TIMEOUT=60 worker python scripts/download_models.py --group $group --download
        if ($LASTEXITCODE -ne 0) { throw "Model setup failed for $group. Rerun to resume the download." }
    }
    $composeArgs += @('-f','docker-compose.offline.yml')
    & docker @composeArgs up -d --no-build
    if ($LASTEXITCODE -ne 0) { throw 'Backend startup failed.' }
    Write-Host 'Ready. Open dist\DeepScene-Gallery-3.2.1.exe. Cached inference runs offline.'
} finally {
    Pop-Location
}
