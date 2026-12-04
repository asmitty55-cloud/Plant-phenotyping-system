# Development

## Project layout

- `main.py`: source-checkout entry point.
- `src/pt/api/`: Flask dashboard and app orchestration.
- `src/pt/device/`: ADB, phone capture, and network-camera integrations.
- `src/pt/core/`: analysis, calibration, persistence, and shared utilities.
- `src/pt/pipeline/`: command-line processing pipelines.
- `configs/`: default device and experiment configuration.
- `tests/`: automated tests.
- `offline/`: Windows x64 runtime, wheels, and ADB bundled for offline users.
- `ptcapture.apk`: prebuilt Android client installed automatically on first phone use.

Runtime state is rooted beside the checkout when writable, or under the user's local app-data directory when it is not. Set `PT_DATA_ROOT` to choose another writable data location.

## Develop

Use Python 3.13 x64, which matches the bundled Windows runtime and CI:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

For a Windows offline smoke-test, `test.bat` uses the bundled runtime and wheelhouse and isolates all test data in a temporary directory.

## Run from a checkout

Run `run.bat` on Windows. The script uses the checkout's `.runtime`, bundled ADB and FFmpeg, and local dependencies. For development on other platforms, install `requirements.txt` in the active environment and run:

```powershell
python main.py
```

The app's default dashboard is at `http://127.0.0.1:5000`.

## Build the Android capture app

`build_apk.bat` requires a JDK and Android SDK platform/build-tools configured through `JAVA_HOME`, `ANDROID_HOME`, `PT_ANDROID_PLATFORM`, and `PT_ANDROID_BUILD_TOOLS`. The prebuilt `ptcapture.apk` is included for normal offline installs; rebuilding it is only needed when changing the Android client.
