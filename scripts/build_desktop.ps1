param([string]$PythonExecutable = 'python')
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    & $PythonExecutable -m PyInstaller --noconfirm --onefile --windowed --name DeepScene-Gallery-3.2.1 --distpath dist --workpath build/desktop-gallery-3.2.1 --specpath build --paths . --add-data "$projectDir/desktop/cycles_scene.py;." --exclude-module torch --exclude-module transformers --exclude-module huggingface_hub --exclude-module numpy --exclude-module cv2 --exclude-module matplotlib launch_studio.py
    if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
    $report = Join-Path $projectDir ("build/desktop-gallery-3.2.1/packaged-startup-" + [guid]::NewGuid().ToString() + '.json')
    $testRun = Start-Process -FilePath "$projectDir/dist/DeepScene-Gallery-3.2.1.exe" -WorkingDirectory $env:TEMP -ArgumentList @('--self-test-report', "`"$report`"") -WindowStyle Hidden -PassThru
    if (-not $testRun.WaitForExit(60000)) { throw 'Packaged startup check timed out.' }
    if ($testRun.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $report)) { throw 'Packaged startup check failed.' }
    $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    if (-not $result.passed -or -not $result.frozen) { throw 'Packaged interface verification failed.' }
    Write-Host "Created and startup-tested $projectDir\dist\DeepScene-Gallery-3.2.1.exe"
} finally {
    Pop-Location
}
