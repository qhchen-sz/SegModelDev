@echo off
setlocal
REM ===========================================================================
REM  One-click pipeline for an add-images round:
REM    labels -> split -> silie crops -> tiles -> self-check -> smoke -> train -> export
REM
REM  Usage:
REM    run_add_more.bat <config.yaml> <run_tag> [--skip-smoke] [--skip-train]
REM                               [--skip-export] [--skip-eval]
REM
REM  Example:
REM    run_add_more.bat config_sw_s4_more3.yaml sw_s4_more3
REM
REM  Every step stops the whole run on error. Training logs go to
REM    <this dir>\logs\train_<run_tag>.log
REM ===========================================================================

set "PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe"
set "HERE=%~dp0"
set "CFG=%~1"
set "TAG=%~2"
if "%CFG%"=="" goto :usage
if "%TAG%"=="" goto :usage
shift
shift

set "SKIP_SMOKE="
set "SKIP_TRAIN="
set "SKIP_EXPORT="
set "SKIP_EVAL="
:parse
if "%~1"=="" goto :go
if /i "%~1"=="--skip-smoke"  set "SKIP_SMOKE=1"
if /i "%~1"=="--skip-train"  set "SKIP_TRAIN=1"
if /i "%~1"=="--skip-export" set "SKIP_EXPORT=1"
if /i "%~1"=="--skip-eval"   set "SKIP_EVAL=1"
shift
goto :parse

:go
if not exist "%HERE%logs" mkdir "%HERE%logs"
set "LOG=%HERE%logs\run_add_more_%TAG%.log"
echo === add-images round: tag=%TAG% ===
echo config: %CFG%
echo log   : %LOG%
echo.

echo [1/8] append labels (ISAT json -^> YOLO txt)
"%PY%" "%HERE%scripts\add_more_labels.py" --config "%CFG%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo [2/8] append split (prev lists as prefix, new images 8:2)
"%PY%" "%HERE%scripts\split_more.py" --config "%CFG%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo [3/8] silie crops (copy-paste material)
"%PY%" "%HERE%scripts\preprocess_silie_crops_more.py" --config "%CFG%" --report "crops_%TAG%_report.json" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo [4/8] tile conversion (640 / stride, bg sampling)
"%PY%" "%HERE%scripts\convert_strat_b_more.py" --config "%CFG%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

echo [5/8] dataset self-check
"%PY%" "%HERE%scripts\validate_dataset_more.py" --config "%CFG%" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail

if not "%SKIP_SMOKE%"=="1" (
  echo [6/8] smoke: 1 epoch, tag %TAG%_smoke
  "%PY%" "%HERE%..\scripts\pipeline\train_strat_b.py" --config "%CFG%" --tag "%TAG%_smoke" --epochs 1 --no_resume
  if errorlevel 1 goto :fail
) else (
  echo [6/8] smoke: skipped
)

if not "%SKIP_TRAIN%"=="1" (
  echo [7/8] full training, tag %TAG%  ^(log: %LOG%^)
  "%PY%" -u "%HERE%..\scripts\pipeline\train_strat_b.py" --config "%CFG%" --tag "%TAG%" --no_resume >> "%LOG%" 2>&1
  if errorlevel 1 goto :fail
) else (
  echo [7/8] training: skipped
)

if not "%SKIP_EXPORT%"=="1" (
  echo [8/8] export ONNX + fp16 engine
  "%PY%" "%HERE%scripts\export_engine_more.py" --config "%CFG%" --run "%TAG%" --name "%TAG%" >> "%LOG%" 2>&1
  if errorlevel 1 goto :fail
) else (
  echo [8/8] export: skipped
)

if not "%SKIP_EVAL%"=="1" (
  echo [eval] score all runs on combined / per-generation / new
  "%PY%" "%HERE%scripts\eval_compare_more.py" --config "%CFG%" --runs "%TAG%" --out-dir "%HERE%validation_%TAG%" >> "%LOG%" 2>&1
  if errorlevel 1 goto :fail
)

echo.
echo [OK] round %TAG% finished. log: %LOG%
exit /b 0

:fail
echo.
echo [FAIL] step failed, see %LOG%
exit /b 1

:usage
echo Usage: run_add_more.bat ^<config.yaml^> ^<run_tag^> [--skip-smoke] [--skip-train] [--skip-export] [--skip-eval]
exit /b 2
