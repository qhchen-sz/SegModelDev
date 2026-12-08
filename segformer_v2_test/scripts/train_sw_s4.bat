@echo off
setlocal

REM Full training with the sw_s4 recipe. Run from anywhere; DS is derived from this script.
REM Log: <DS>\logs\train_sw_s4.log ; exit code: <DS>\logs\train_sw_s4.exit

set "PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe"
set "DS=%~dp0.."
if not exist "%DS%\logs" mkdir "%DS%\logs"

"%PY%" "%DS%\scripts\pipeline\train_strat_b.py" --config "%DS%\config_sw_s4.yaml" --tag sw_s4 >> "%DS%\logs\train_sw_s4.log" 2>&1
set "RC=%ERRORLEVEL%"
echo %RC% > "%DS%\logs\train_sw_s4.exit"
exit /b %RC%
