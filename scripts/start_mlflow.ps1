# Start the MLflow tracking server and web UI on the project's local tracking database.
#   .\scripts\start_mlflow.ps1                      # http://127.0.0.1:5000
#   .\scripts\start_mlflow.ps1 -Port 5001
#   .\scripts\start_mlflow.ps1 -ArtifactStore minio  # also shows runs whose artifacts live in MinIO
# Pods in minikube reach the server as host.minikube.internal, which -AllowedHosts admits.
# Stop it with Ctrl+C.

param(
    [int]$Port = 5000,
    [ValidateSet("local", "minio")]
    [string]$ArtifactStore = "local",
    [string]$AllowedHosts = "localhost:*,127.0.0.1:*,host.minikube.internal:*"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
$db = (Join-Path $root "mlruns\mlflow.db") -replace '\\', '/'
$artifacts = ([System.Uri](Join-Path $root "mlruns\artifacts")).AbsoluteUri
New-Item -ItemType Directory -Force (Join-Path $root "mlruns\artifacts") | Out-Null

$env:MLFLOW_DISABLE_AGENT_HINT = "1"
if ($ArtifactStore -eq "minio") {
    . (Join-Path $PSScriptRoot "load_env.ps1")
    if (-not $env:MLFLOW_S3_ENDPOINT_URL) {
        $scheme = if ($env:MINIO_SECURE -eq "true") { "https" } else { "http" }
        $env:MLFLOW_S3_ENDPOINT_URL = "${scheme}://$($env:MINIO_ENDPOINT)"
    }
}

Write-Host "MLflow UI: http://127.0.0.1:$Port  (backend sqlite:///$db, artifact store: $ArtifactStore)"
& $python -m mlflow server `
    --backend-store-uri "sqlite:///$db" `
    --default-artifact-root $artifacts `
    --host 127.0.0.1 `
    --port $Port `
    --workers 1 `
    --allowed-hosts $AllowedHosts
