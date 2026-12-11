$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    python -m PyInstaller --noconfirm --onefile --windowed --name DeepScene-Gallery-3.2 --distpath dist --workpath build/desktop-gallery-3.2 --specpath build --paths . --add-data "$projectDir/desktop/cycles_scene.py;." --exclude-module torch --exclude-module transformers --exclude-module huggingface_hub --exclude-module numpy --exclude-module cv2 --exclude-module matplotlib desktop/studio3.py
    if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
    Write-Host "Created $projectDir\dist\DeepScene-Gallery-3.2.exe"
} finally {
    Pop-Location
}
