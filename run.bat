@echo off
setlocal
set "ROOT=%~dp0"
call "%ROOT%setup.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

set "PT_DATA_ROOT=%ROOT%"
set "PT_ADB=%ROOT%offline\platform-tools\adb.exe"
set "PATH=%ROOT%offline\platform-tools;%PATH%"
"%ROOT%.runtime\python.exe" "%ROOT%launch_observatory.py"
if errorlevel 1 (
    echo ERROR: Plant Observatory did not start. Check port 5000 and try again.
    pause
    exit /b 1
)
