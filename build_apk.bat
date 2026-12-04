@echo off
setlocal
cd /d "%~dp0"
if not defined ANDROID_HOME set "ANDROID_HOME=%ANDROID_SDK_ROOT%"
if not defined ANDROID_HOME set "ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk"
if not defined PT_ANDROID_PLATFORM set "PT_ANDROID_PLATFORM=android-36.1"
if not defined PT_ANDROID_BUILD_TOOLS set "PT_ANDROID_BUILD_TOOLS=36.0.0"
if defined JAVA_HOME set "PATH=%JAVA_HOME%\bin;%PATH%"
set "PATH=%ANDROID_HOME%\build-tools\%PT_ANDROID_BUILD_TOOLS%;%ANDROID_HOME%\platform-tools;%PATH%"

if not exist "%ANDROID_HOME%\platforms\%PT_ANDROID_PLATFORM%\android.jar" (
    echo ERROR: Android platform %PT_ANDROID_PLATFORM% was not found under %ANDROID_HOME%.
    echo Install that platform or set PT_ANDROID_PLATFORM to an installed platform.
    exit /b 1
)
if not exist "%ANDROID_HOME%\build-tools\%PT_ANDROID_BUILD_TOOLS%\aapt.exe" (
    echo ERROR: Android build-tools %PT_ANDROID_BUILD_TOOLS% were not found under %ANDROID_HOME%.
    echo Install those build-tools or set PT_ANDROID_BUILD_TOOLS to an installed version.
    exit /b 1
)
where javac >nul 2>&1
if errorlevel 1 (
    echo ERROR: Java compiler javac was not found. Set JAVA_HOME or add javac to PATH.
    exit /b 1
)
set "PLATFORM=%PT_ANDROID_PLATFORM%"
set "BUILD_TOOLS=%PT_ANDROID_BUILD_TOOLS%"
if not exist build mkdir build
set "KEYSTORE=%~dp0build\debug.keystore"

if not exist "%KEYSTORE%" (
    keytool -genkeypair -v -keystore "%KEYSTORE%" -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -dname "CN=Android Debug,O=Android,C=US" -validity 10000
    if errorlevel 1 (
        echo ERROR: Could not create the Android debug signing key.
        exit /b 1
    )
)

echo Building PT Capture APK for %PLATFORM%...
echo.

REM Create build directory
if not exist build mkdir build
cd build

REM Clean old classes
if exist com rd /s /q com

REM Compile Java
echo Compiling Java source...
javac -source 8 -target 8 -d . -cp ".;%ANDROID_HOME%\platforms\%PLATFORM%\android.jar" ..\src\pt\device\android\CaptureActivity.java
if %errorlevel% neq 0 (
    echo ERROR: Java compilation failed
    cd ..
    exit /b 1
)

REM Create R.java (minimal)
echo Creating R.java...
echo package com.pt.capture; public final class R { public static final class string { public static final int app_name = 0x7f040000; } } > R.java
javac -d . -cp ".;%ANDROID_HOME%\platforms\%PLATFORM%\android.jar" R.java

REM Generate classes.dex using d8
echo Generating classes.dex...
java -cp "%ANDROID_HOME%\build-tools\%BUILD_TOOLS%\lib\d8.jar;." com.android.tools.r8.D8 --lib "%ANDROID_HOME%\platforms\%PLATFORM%\android.jar" --output . com\pt\capture\*.class

if not exist classes.dex (
    echo ERROR: classes.dex generation failed
    cd ..
    exit /b 1
)

REM Create APK structure
mkdir res
mkdir res\values
echo ^<?xml version="1.0" encoding="utf-8"?^>^<resources^>^<string name="app_name"^>PT Capture^</string^>^</resources^> > res\values\strings.xml

REM Package resources
aapt package -f -M ..\src\pt\device\android\AndroidManifest.xml -S res -I "%ANDROID_HOME%\platforms\%PLATFORM%\android.jar" -F PTCapture.unsigned.apk

REM Add classes.dex
aapt add PTCapture.unsigned.apk classes.dex

REM Sign APK (debug key)
echo Signing APK...
call apksigner sign --ks "%KEYSTORE%" --ks-pass pass:android --min-sdk-version 19 --out ..\ptcapture.apk PTCapture.unsigned.apk
if errorlevel 1 (
    echo ERROR: APK signing failed.
    cd ..
    exit /b 1
)


cd ..
echo.
echo APK built successfully: ptcapture.apk
