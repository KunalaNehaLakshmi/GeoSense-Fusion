$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "== GeoSense-Fusion environment setup ==" -ForegroundColor Cyan
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    py -3.11 --version
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11 is required. Install Python 3.11 x64 and retry." }
    py -3.11 -m venv .venv
} else {
    python --version
    python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw "Could not create virtual environment." }

$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip setuptools wheel
& $venvPython -m pip install -e .
& $venvPython -m pip install -r requirements.txt

# CUDA wheels are installed separately from the general requirements.
# If the selected PyTorch CUDA wheel index is temporarily unavailable, install
# a current CUDA-enabled PyTorch build using the official selector:
# https://pytorch.org/get-started/locally/
& $venvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

& $venvPython -m ipykernel install --user --name geosense-fusion --display-name "GeoSense-Fusion (Python 3.11)"

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "In VS Code: Ctrl+Shift+P -> Python: Select Interpreter -> .venv"
Write-Host "In a notebook: Select Kernel -> GeoSense-Fusion (Python 3.11)"
Write-Host "Verify CUDA with: .\.venv\Scripts\python.exe -c `"import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')`""
