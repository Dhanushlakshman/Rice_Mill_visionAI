param(
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtimePython = 'D:\conda\envs\ai_gpu\python.exe'
$dashboardUrl = 'http://127.0.0.1:8501'

Set-Location -LiteralPath $projectRoot

if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
    Write-Error "Python runtime not found: $runtimePython"
}

Write-Host 'Rice Mill Vision AI - Combined Operations MVP' -ForegroundColor Green
Write-Host "Project: $projectRoot"

& $runtimePython -c "import fastapi, uvicorn, ultralytics, paddleocr, cv2, yaml" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing missing packages from requirements.txt...' -ForegroundColor Yellow
    & $runtimePython -m pip install -r (Join-Path $projectRoot 'requirements.txt') --timeout 120
    if ($LASTEXITCODE -ne 0) {
        Write-Error 'Package installation failed.'
    }
}

if (-not $NoBrowser) {
    $browserCommand = "Start-Sleep -Seconds 3; Start-Process '$dashboardUrl'"
    Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', $browserCommand
}

Write-Host "Starting frontend and backend at $dashboardUrl" -ForegroundColor Cyan
Write-Host 'Press Ctrl+C to stop the application.' -ForegroundColor DarkGray
& $runtimePython (Join-Path $projectRoot 'app.py')
