@echo off
setlocal
cd /d "%~dp0"

if exist "dist\Stop Latest Paper Radar.cmd" (
    call "dist\Stop Latest Paper Radar.cmd"
    if %errorlevel% equ 0 goto :done
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "stop_paper_radar.py"
) else (
    py -3 "stop_paper_radar.py"
)

:done
endlocal
