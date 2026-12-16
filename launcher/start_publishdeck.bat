@echo off
cd /d "%~dp0\.."
where uv >nul 2>nul
if errorlevel 1 (
  echo [PublishDeck] Installing uv...
  powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
if not exist ".venv\Scripts\python.exe" (
  echo [PublishDeck] Creating Python 3.12 virtual environment...
  uv sync
)
start "" http://127.0.0.1:8788
uv run publishdeck web-ui --host 0.0.0.0 --port 8788
pause
