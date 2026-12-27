@echo off
TITLE AI Email Spam Detector
echo ========================================================
echo   AI Email Spam Detector - Startup Launcher
echo   3rd-Year B.Tech CSE Machine Learning Project
echo ========================================================
echo.

:: Check Python / Py Launcher
py -3 --version >nul 2>&1
if %errorlevel% neq 0 (
    python --version >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ERROR] Python is not installed or not in PATH!
        echo Please install Python 3.10+ from python.org
        pause
        exit /b 1
    ) else (
        set PYCMD=python
    )
) else (
    set PYCMD=py -3
)

:: Train model if missing
if not exist "models\spam_model.pkl" (
    echo [*] Model artifacts not found. Starting training pipeline...
    %PYCMD% train_model.py
    if %errorlevel% neq 0 (
        echo [ERROR] Model training failed!
        pause
        exit /b 1
    )
)

echo.
echo [*] Starting Flask web server...
echo [*] Open in browser: http://127.0.0.1:5000
echo.
%PYCMD% app.py

pause
