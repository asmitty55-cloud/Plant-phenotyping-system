@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHON=%ROOT%.runtime\python.exe"
set "PYTHON_INSTALLER=%ROOT%offline\python\python-3.13.17-amd64.exe"
set "WHEELHOUSE=%ROOT%offline\wheels"

if not exist "%PYTHON_INSTALLER%" (
    echo ERROR: Bundled Python installer is missing:
    echo   %PYTHON_INSTALLER%
    echo Copy the complete GitHub download, including the offline folder.
    exit /b 1
)
if not exist "%ROOT%offline\platform-tools\adb.exe" (
    echo ERROR: Bundled Android Debug Bridge is missing:
    echo   %ROOT%offline\platform-tools\adb.exe
    exit /b 1
)
if not exist "%ROOT%ptcapture.apk" (
    echo ERROR: Bundled Android capture client is missing:
    echo   %ROOT%ptcapture.apk
    exit /b 1
)
if not exist "%WHEELHOUSE%\*.whl" (
    echo ERROR: Python wheelhouse is missing or empty:
    echo   %WHEELHOUSE%
    exit /b 1
)

set "PT_DATA_ROOT=%ROOT%"
set "PT_ADB=%ROOT%offline\platform-tools\adb.exe"
set "PATH=%ROOT%offline\platform-tools;%PATH%"

if exist "%PYTHON%" goto python_ready
echo Installing bundled Python 3.13 locally...
"%PYTHON_INSTALLER%" /quiet InstallAllUsers=0 TargetDir="%ROOT%.runtime" Include_pip=1 Include_launcher=0 Include_test=0 Shortcuts=0 PrependPath=0
if errorlevel 1 (
    echo ERROR: Python installation failed.
    exit /b 1
)
if exist "%PYTHON%" goto python_ready

set "REGISTERED_PYTHON_DIR="
for /f "tokens=2,*" %%A in ('reg query "HKCU\Software\Python\PythonCore\3.13\InstallPath" /ve 2^>nul') do if /i "%%A"=="REG_SZ" if exist "%%B\python.exe" set "REGISTERED_PYTHON_DIR=%%B"
if not defined REGISTERED_PYTHON_DIR (
    for /f "tokens=2,*" %%A in ('reg query "HKLM\Software\Python\PythonCore\3.13\InstallPath" /ve 2^>nul') do if /i "%%A"=="REG_SZ" if exist "%%B\python.exe" set "REGISTERED_PYTHON_DIR=%%B"
)
if not defined REGISTERED_PYTHON_DIR goto repair_stale_python
echo Creating the local runtime from the existing Python 3.13 installation...
"%REGISTERED_PYTHON_DIR%\python.exe" -m venv "%ROOT%.runtime"
if errorlevel 1 (
    echo ERROR: Could not create the local runtime from the registered Python installation.
    exit /b 1
)
if not exist "%PYTHON%" (
    echo ERROR: Virtual environment creation finished without creating %PYTHON%.
    exit /b 1
)
goto python_ready

:repair_stale_python
echo No registered Python 3.13 executable is available. Removing the stale installer registration...
"%PYTHON_INSTALLER%" /uninstall /quiet
if errorlevel 1 (
    echo ERROR: Could not remove the stale Python installer registration.
    exit /b 1
)
echo Reinstalling bundled Python 3.13 locally...
"%PYTHON_INSTALLER%" /quiet InstallAllUsers=0 TargetDir="%ROOT%.runtime" Include_pip=1 Include_launcher=0 Include_test=0 Shortcuts=0 PrependPath=0
if errorlevel 1 (
    echo ERROR: Python reinstallation failed.
    exit /b 1
)
if not exist "%PYTHON%" (
    echo ERROR: Python reinstallation finished without creating %PYTHON%.
    exit /b 1
)

:python_ready

"%PYTHON%" -m pip install --help >nul 2>&1
if errorlevel 1 goto repair_pip
goto pip_ready

:repair_pip
echo The bundled pip installation is incomplete. Repairing it from Python's local pip wheel...
set "PIP_BOOTSTRAP_WHEEL="
for %%F in ("%ROOT%.runtime\Lib\ensurepip\_bundled\pip-*.whl") do if exist "%%~fF" set "PIP_BOOTSTRAP_WHEEL=%%~fF"
if not defined PIP_BOOTSTRAP_WHEEL (
    echo ERROR: Python's bundled pip wheel is missing:
    echo   %ROOT%.runtime\Lib\ensurepip\_bundled
    exit /b 1
)
set "PIP_ORIGINAL_PYTHONPATH=%PYTHONPATH%"
set "PYTHONPATH=%PIP_BOOTSTRAP_WHEEL%;%PYTHONPATH%"
"%PYTHON%" -m pip install --no-index --force-reinstall --no-deps "%PIP_BOOTSTRAP_WHEEL%"
if errorlevel 1 (
    echo ERROR: Could not repair pip from Python's bundled wheel.
    exit /b 1
)
set "PYTHONPATH=%PIP_ORIGINAL_PYTHONPATH%"
"%PYTHON%" -m pip install --help >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is still unable to start after repair.
    exit /b 1
)

:pip_ready
"%PYTHON%" -c "import cv2, flask, matplotlib, numpy, pandas, PIL, reportlab, scipy, setuptools, skimage, wheel, yaml, pytest" >nul 2>&1
if not errorlevel 1 goto verify_tools

echo Installing app and test dependencies from the offline wheelhouse...
"%PYTHON%" -m pip install --no-index --find-links "%WHEELHOUSE%" -r "%ROOT%requirements.txt" -r "%ROOT%requirements-test.txt" -r "%ROOT%requirements-build.txt"
if errorlevel 1 (
    echo ERROR: Offline dependency installation failed.
    echo Check the pip error above and confirm the wheelhouse matches Windows x64 Python 3.13.
    exit /b 1
)

"%PYTHON%" -c "import cv2, flask, matplotlib, numpy, pandas, PIL, reportlab, scipy, setuptools, skimage, wheel, yaml, pytest"
if errorlevel 1 (
    echo ERROR: Dependency verification failed after installation.
    exit /b 1
)

:verify_tools
"%PT_ADB%" version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Bundled ADB failed its version check.
    exit /b 1
)
echo.
echo Plant Phenotyping System is ready.
echo Runtime: %PYTHON%
echo Data:    %PT_DATA_ROOT%
exit /b 0
