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

if not exist "%PYTHON%" (
    echo Installing bundled Python 3.13 locally...
    "%PYTHON_INSTALLER%" /quiet InstallAllUsers=0 TargetDir="%ROOT%.runtime" Include_pip=1 Include_launcher=0 Include_test=0 Shortcuts=0 PrependPath=0
    if errorlevel 1 (
        echo ERROR: Python installation failed.
        exit /b 1
    )
)
if not exist "%PYTHON%" (
    echo ERROR: Python installation finished without creating %PYTHON%.
    exit /b 1
)

"%PYTHON%" -c "import cv2, flask, matplotlib, numpy, pandas, PIL, reportlab, scipy, setuptools, skimage, wheel, yaml, pytest" >nul 2>&1
if not errorlevel 1 goto verify_tools

echo Installing app and test dependencies from the offline wheelhouse...
"%PYTHON%" -m pip install --no-index --find-links "%WHEELHOUSE%" -r "%ROOT%requirements.txt" -r "%ROOT%requirements-test.txt" -r "%ROOT%requirements-build.txt"
if errorlevel 1 (
    echo ERROR: Offline dependency installation failed.
    echo Confirm the complete wheelhouse is present and matches Windows x64 Python 3.13.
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
