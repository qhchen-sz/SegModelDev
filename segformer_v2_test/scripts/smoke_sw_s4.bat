@echo off
setlocal

REM 1-epoch smoke test with a separate tag. It does NOT touch runs_strat\sw_s4.
REM Delete <DS>\runs_strat\sw_s4_smoke after inspecting the output.

set "PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe"
set "DS=%~dp0.."

"%PY%" "%DS%\scripts\pipeline\train_strat_b.py" --config "%DS%\config_sw_s4.yaml" --tag sw_s4_smoke --epochs 1 --no_resume
exit /b %ERRORLEVEL%
