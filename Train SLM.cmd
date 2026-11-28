@echo off
cd /d "%~dp0"
if not exist "build\slm.exe" powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\build.ps1"
if not exist "build\slm.exe" goto end
if not exist checkpoints mkdir checkpoints
if exist "checkpoints\slm.bin" (
    "build\slm.exe" train --data "data\train.txt" --resume "checkpoints\slm.bin" --steps 1000
) else (
    "build\slm.exe" train --data "data\train.txt" --out "checkpoints\slm.bin" --steps 1000
)
:end
pause
