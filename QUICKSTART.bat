@echo off
REM =============================================================================
REM Quick Start Script for Handwritten Digit Recognition System
REM Windows Batch File
REM =============================================================================

echo.
echo ============================================================================
echo   Handwritten Digit Recognition System - Quick Start
echo ============================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/5] Python detected
python --version

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo.
    echo [2/5] Creating virtual environment...
    python -m venv venv
    echo Virtual environment created
) else (
    echo.
    echo [2/5] Virtual environment already exists
)

REM Activate virtual environment
echo.
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo.
echo [4/5] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt

REM Create required directories
echo.
echo [5/5] Creating project directories...
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "reports" mkdir reports

echo.
echo ============================================================================
echo   Setup Complete!
echo ============================================================================
echo.
echo Next steps:
echo   1. Train models:     jupyter notebook notebooks/Handwritten_Digits_End_To_End.ipynb
echo   2. Run tests:        pytest tests/ -v
echo   3. Start API:        uvicorn api.app:app --reload
echo   4. View docs:        Open http://localhost:8000/docs in browser
echo.
echo To start Jupyter Notebook now, press any key...
pause >nul
jupyter notebook notebooks/Handwritten_Digits_End_To_End.ipynb
