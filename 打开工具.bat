@echo off
setlocal
chcp 65001 >nul
title 打开标注工具
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run
where python >nul 2>nul
if errorlevel 1 (
  echo 找不到 Python：请确认项目里的 .venv 可用，或系统 Python 已加入 PATH。
  pause
  exit /b 1
)
set "PY=python"

:run
"%PY%" "launch_studio.py" %*
if errorlevel 1 pause
endlocal
