@rem Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
@echo off
setlocal DisableDelayedExpansion
title WanGP CUDA Graph Diagnostic v2
set "GRAPH_TASK=%~f1"
if not defined GRAPH_TASK set "GRAPH_TASK=error_queue.zip"
set "GRAPH_SCRIPT=%~dp0diagnose_cuda_graph.py"
pushd "%~dp0"
if not exist "wgp.py" if exist "..\wgp.py" cd ..
if not exist "wgp.py" (
    echo Extract the entire WanGP-Graph-v2 folder next to wgp.py.
    goto failed
)
if not exist "%~dp0cuda_graph_probe.py" (
    echo The probe is missing. Extract the entire WanGP-Graph-v2 folder from the ZIP first.
    goto failed
)
if not exist "%GRAPH_TASK%" (
    echo Drag the failed queue ZIP or the saved settings JSON onto this file.
    goto failed
)
echo WanGP CUDA Graph Diagnostic v2. Close WanGP and other GPU jobs before starting.
echo Testing the first task offline on profile 4. Please let all comparisons finish.
echo Each test has its own process. Failures are expected. Only share report.txt.
powershell.exe -NoProfile -Command ^
  "$ErrorActionPreference='Stop'; $python=$null; $folder=$null;" ^
  "foreach($file in '.manager\conda.json','.manager\installation.json','..\.manager\installation.json') {" ^
  "  if(Test-Path -LiteralPath $file) {" ^
  "    $record=Get-Content -LiteralPath $file -Encoding UTF8 -Raw | ConvertFrom-Json;" ^
  "    $folder=$record.active.environment;" ^
  "    if($folder -and ![IO.Path]::IsPathRooted($folder)) { $folder=Join-Path (Get-Item -LiteralPath $file).Directory.Parent.FullName $folder }; break" ^
  "  }" ^
  "}; if(!$folder -and (Test-Path -LiteralPath 'envs.json')) {" ^
  "  $registry=Get-Content -LiteralPath 'envs.json' -Raw -Encoding UTF8 | ConvertFrom-Json;" ^
  "  if($registry.active) { $folder=$registry.envs.($registry.active).path }" ^
  "}; foreach($dir in $folder,'.venv','venv','env_uv','env') {" ^
  "  if(!$dir) {continue}; foreach($name in 'Scripts\python.exe','python.exe') {" ^
  "    $candidate=Join-Path $dir $name; if(Test-Path -LiteralPath $candidate -PathType Leaf) { $python=(Get-Item -LiteralPath $candidate).FullName; break }" ^
  "  }; if($python) {break}" ^
  "}; if(!$python) { $python='python' }; & $python -u $env:GRAPH_SCRIPT $env:GRAPH_TASK --profile 4; exit $LASTEXITCODE"
set "result=%errorlevel%"
goto end
:failed
set "result=2"
:end
popd
pause
exit /b %result%
