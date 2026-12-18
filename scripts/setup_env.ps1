param(
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment with Python $PythonVersion..."
    py "-$PythonVersion" -m venv .venv
}

$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements-dev.txt

Write-Host "`nRunning health check..."
& $python scripts\health_check.py
