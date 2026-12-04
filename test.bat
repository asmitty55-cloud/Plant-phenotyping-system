@echo off
setlocal
set "ROOT=%~dp0"
call "%ROOT%setup.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

set "PT_TEST_ROOT=%TEMP%\plant-phenotyping-tests-%RANDOM%-%RANDOM%"
mkdir "%PT_TEST_ROOT%"
if errorlevel 1 (
    echo ERROR: Could not create isolated test data directory: %PT_TEST_ROOT%
    pause
    exit /b 1
)
set "PT_DATA_ROOT=%PT_TEST_ROOT%"
set "PYTHONPATH=%ROOT%;%ROOT%src;%PYTHONPATH%"
"%ROOT%.runtime\python.exe" -m pytest "%ROOT%tests" -q
set "TEST_RESULT=%ERRORLEVEL%"
rmdir /s /q "%PT_TEST_ROOT%"
if not "%TEST_RESULT%"=="0" (
    echo.
    echo Tests failed with exit code %TEST_RESULT%.
    pause
    exit /b %TEST_RESULT%
)
echo All tests passed.
pause
