@echo off
setlocal EnableExtensions
set "SRC=%~dp0"
set "DEST=%LOCALAPPDATA%\Programs\MemAudit-Lite"

taskkill /IM MemAudit-Lite.exe /F >nul 2>nul
if exist "%DEST%" rmdir /S /Q "%DEST%"
mkdir "%DEST%" >nul 2>nul

powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%SRC%payload.zip' -DestinationPath '%DEST%' -Force"
if errorlevel 1 (
  echo Extraction failed. Please extract the whole archive and try again.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SRC%install.ps1" -Dest "%DEST%"
if errorlevel 1 (
  echo Failed to create shortcuts.
  pause
  exit /b 1
)
start "" "%DEST%\MemAudit-Lite.exe"
exit /b 0
