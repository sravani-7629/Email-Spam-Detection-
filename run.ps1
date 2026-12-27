# AI Email Spam Detector - PowerShell Startup Script
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  AI Email Spam Detector - Startup Launcher" -ForegroundColor Yellow
Write-Host "  3rd-Year B.Tech CSE Machine Learning Project" -ForegroundColor Gray
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

$pythonCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCmd = "py -3"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
} else {
    Write-Host "[ERROR] Python was not found in PATH!" -ForegroundColor Red
    Write-Host "Please install Python 3.10+ and re-run."
    Exit 1
}

# Verify model
if (-not (Test-Path "models\spam_model.pkl")) {
    Write-Host "[*] Model artifacts not found. Starting training pipeline..." -ForegroundColor Yellow
    Invoke-Expression "$pythonCmd train_model.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Training script encountered an issue." -ForegroundColor Red
        Exit 1
    }
}

Write-Host ""
Write-Host "[*] Starting Flask web server..." -ForegroundColor Green
Write-Host "[*] Open in your browser: http://127.0.0.1:5000" -ForegroundColor Cyan
Write-Host ""
Invoke-Expression "$pythonCmd app.py"
