$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Virtual environment .venv not found. Run: py -3.12 -m venv .venv"
}

& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m pytest -v
& .\.venv\Scripts\pyinstaller.exe --noconfirm --clean packaging\human2sl.spec

Write-Output "Build complete: $Root\dist\human2sl\human2sl.exe"
Pop-Location
