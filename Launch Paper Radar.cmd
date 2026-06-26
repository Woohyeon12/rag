@echo off
setlocal
cd /d "%~dp0"

if exist "dist\Open Latest Paper Radar.cmd" (
    call "dist\Open Latest Paper Radar.cmd"
    if %errorlevel% equ 0 goto :done
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "launch_paper_radar.py"
    if %errorlevel% equ 0 goto :done
)

py -3 "launch_paper_radar.py"

:done
endlocal
