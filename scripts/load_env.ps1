# Load KEY=VALUE pairs from .env into the current PowerShell session.
# Dot-source it so the variables persist:  . .\scripts\load_env.ps1

$envFile = Join-Path (Split-Path -Parent $PSScriptRoot) ".env"
if (-not (Test-Path $envFile)) {
    Write-Error ".env not found. Copy .env.example to .env and set your credentials."
    return
}

$loaded = @()
foreach ($line in Get-Content $envFile) {
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
        $value = $Matches[2].Trim().Trim('"').Trim("'")
        Set-Item -Path "Env:$($Matches[1])" -Value $value
        $loaded += $Matches[1]
    }
}
Write-Host "Loaded from .env: $($loaded -join ', ')"
