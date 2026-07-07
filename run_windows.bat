@echo off
REM Convenience launcher for Windows.
cd /d "%~dp0"

if not exist ".venv" (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo Installing/upgrading dependencies (this can take a while the first time)...
python -m pip install --upgrade pip -q
REM CPU-only torch wheel first, so we don't accidentally pull a huge CUDA build.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu -q
python -m pip install -r requirements.txt -q

echo.
echo Starting server at http://localhost:8000 ...
python main.py

pause
