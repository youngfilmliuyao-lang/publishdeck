@echo off
cd /d "%~dp0\.."
where uv >nul 2>nul
if errorlevel 1 (
  powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
if not exist ".venv\Scripts\python.exe" uv sync
for /f "usebackq delims=" %%i in (`uv run python -c "from yt_autodub.config import load_settings; print(load_settings('config/settings.yaml').models.models_root)"`) do set "MODELS_ROOT=%%i"
echo [PublishDeck] Setting up AI models in: %MODELS_ROOT%
uv run publishdeck setup-models --models-root "%MODELS_ROOT%"
pause
