@echo off
cd /d "%~dp0"
if not exist "build\slm.exe" goto missing
if not exist "checkpoints\slm.bin" goto missing
"build\slm.exe" chat --model "checkpoints\slm.bin" --temperature 0.7 --tokens 180
goto end
:missing
echo Train SLM first by opening Train SLM.cmd.
:end
pause
