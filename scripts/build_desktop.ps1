$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    python -m PyInstaller --noconfirm --onefile --windowed --name DeepScene-Gallery --distpath dist --workpath build/desktop-gallery --specpath build --paths . --add-data "$projectDir/desktop/cycles_scene.py;." --exclude-module numpy --exclude-module cv2 --exclude-module matplotlib desktop/studio3.py
    if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
    Write-Host "Created $projectDir\dist\DeepScene-Gallery.exe"
} finally {
    Pop-Location
}
