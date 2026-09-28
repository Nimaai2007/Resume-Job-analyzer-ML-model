```bat
@echo off
setlocal EnableExtensions
title Resume and Job AI

cd /d "%~dp0"

REM Make project root available to Python
set "PYTHONPATH=%CD%"

echo.
echo ==========================================
echo          RESUME JOB AI
echo ==========================================
echo.

REM ==========================================
REM 1. Check Python
REM ==========================================
echo [1/5] Checking Python...

where python >nul 2>&1

if errorlevel 1 (
    echo.
    echo [ERROR] Python is not installed or not in PATH.
    echo.
    pause
    exit /b 1
)

python --version
echo.

REM ==========================================
REM 2. Create virtual environment
REM ==========================================
echo [2/5] Checking virtual environment...

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv

    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to create virtual environment.
        echo.
        pause
        exit /b 1
    )
) else (
    echo Virtual environment already exists.
)

echo.

REM ==========================================
REM 3. Activate virtual environment
REM ==========================================
echo [3/5] Activating virtual environment...

call ".venv\Scripts\activate.bat"

if errorlevel 1 (
    echo.
    echo [ERROR] Failed to activate virtual environment.
    echo.
    pause
    exit /b 1
)

echo Virtual environment activated.
echo.

REM ==========================================
REM 4. Check/install dependencies
REM ==========================================
echo [4/5] Checking dependencies...

".venv\Scripts\python.exe" -c "import fastapi, uvicorn, httpx, pydantic, sklearn, joblib, pandas, numpy" >nul 2>&1

if errorlevel 1 (
    echo.
    echo Installing required dependencies...
    echo.

    ".venv\Scripts\python.exe" -m pip install -r requirements.txt

    if errorlevel 1 (
        echo.
        echo ==========================================
        echo [ERROR] Dependency installation failed.
        echo ==========================================
        echo.
        pause
        exit /b 1
    )
) else (
    echo All required packages are installed.
)

echo.

REM ==========================================
REM Create .env
REM ==========================================
if not exist ".env" (
    if exist ".env.example" (
        echo Creating .env file...
        copy /Y ".env.example" ".env" >nul
        echo .env created.
    )
)

echo.

REM ==========================================
REM Check / train ML model
REM ==========================================
echo Checking AI model...

if not exist "models\model.joblib" (
    echo.
    echo AI model not found.
    echo Training initial model...
    echo.

    if not exist "models" mkdir "models"

    REM IMPORTANT:
    REM Run as Python module so "app" can be imported
    ".venv\Scripts\python.exe" -m training.train

    if errorlevel 1 (
        echo.
        echo ==========================================
        echo [ERROR] Model training failed.
        echo ==========================================
        echo.
        echo The training script could not be completed.
        echo.
        pause
        exit /b 1
    )

    echo.
    echo AI model created successfully.
) else (
    echo AI model already exists.
)

echo.

REM ==========================================
REM 5. Start FastAPI
REM ==========================================
echo [5/5] Starting Resume Job AI...
echo.

echo ==========================================
echo          SERVER STARTING
echo ==========================================
echo.
echo Dashboard:
echo http://127.0.0.1:8000
echo.
echo API Documentation:
echo http://127.0.0.1:8000/docs
echo.
echo Health Check:
echo http://127.0.0.1:8000/health
echo.
echo ==========================================
echo.
echo Press CTRL+C to stop the server.
echo.

".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo.
echo ==========================================
echo          SERVER STOPPED
echo ==========================================
echo.

pause
```
