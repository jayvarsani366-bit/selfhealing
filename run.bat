@echo off
title Self-Healing SCADA IoT Network
echo ==========================================================
echo    🛡️  Starting Self-Healing SCADA IoT Network  🛡️
echo ==========================================================
echo.

:: Check for virtual environment
if exist heal_venv (
    echo [INFO] Activating virtual environment...
    call heal_venv\Scripts\activate
) else (
    echo [WARNING] No venv found. Using system python.
)

:: Install dependencies
echo [INFO] Checking dependencies...
pip install -r requirements.txt

:: Ask for mode
echo.
echo Select Run Mode:
echo 1. Full Pipeline (Train + Simulate + Dashboard)
echo 2. Simulation with Live Dashboard
echo 3. Dashboard Only (Load Saved Data)
echo 4. Hardware Mode (Connect ESP32)
echo 5. Exit
echo.

set /p choice="Enter choice (1-5): "

if "%choice%"=="1" (
    echo [INFO] Running full pipeline...
    python main.py --mode full
)
if "%choice%"=="2" (
    echo [INFO] Running simulation with live dashboard...
    python main.py --mode dashboard
)
if "%choice%"=="3" (
    echo [INFO] Launching dashboard...
    python main.py --mode dashboard
)
if "%choice%"=="4" (
    echo [INFO] Starting hardware mode...
    python main.py --mode hardware
)
if "%choice%"=="5" (
    exit
)

echo.
echo [INFO] Application stopped.
pause
