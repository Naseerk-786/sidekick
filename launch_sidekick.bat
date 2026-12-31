@echo off
setlocal
pushd "%~dp0" >nul 2>&1 || cd /d "D:\winterintern\sidekick"

set "PYTHONW=%CD%\.venv\Scripts\pythonw.exe"
set "APP=%CD%\app.py"

if not exist "%PYTHONW%" (
    echo [Sidekick] Virtual environment pythonw.exe not found at "%PYTHONW%".
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if /i "%~1"=="--console" (
    "%CD%\.venv\Scripts\python.exe" "%APP%"
    exit /b %ERRORLEVEL%
)

if exist "%CD%\launch_sidekick.vbs" (
    start "" wscript.exe //B //Nologo "%CD%\launch_sidekick.vbs"
) else (
    start "" /B /D "%CD%" "%PYTHONW%" "%APP%" %*
)
endlocal
