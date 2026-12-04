<#
.SYNOPSIS
  Set up whatever is missing, then start Crack Monitor.
.EXAMPLE
  .\run.ps1 -Demo
#>
param(
    [int]$Port = 8000,
    [switch]$Demo,     # (re)create the demo tests
    [switch]$Rebuild   # rebuild the dashboard even if it exists
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# native commands do not raise on failure in Windows PowerShell
function Assert-Success([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit code $LASTEXITCODE)" }
}

$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    uv venv .venv --python 3.11; Assert-Success "Creating the virtual environment"
    uv pip install --python $python -r requirements.txt; Assert-Success "Installing Python packages"
}

if ($Rebuild -or -not (Test-Path web\index.html)) {
    npm --prefix frontend ci --no-fund; Assert-Success "npm ci"
    npm --prefix frontend run build; Assert-Success "Building the dashboard"
}

if (-not (Test-Path models\crack_resnet50.onnx)) {
    Write-Warning "models\crack_resnet50.onnx is missing (see models\README.md). Running without the AI model."
}

if ($Demo) {
    & $python tools\seed_demo.py; Assert-Success "Seeding the demo"
}

& $python -m crackmon --port $Port
