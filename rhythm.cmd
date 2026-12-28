@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=src
python -m eventsift rhythm %*
if "%~1"=="" pause
