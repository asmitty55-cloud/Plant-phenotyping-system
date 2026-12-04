# Installation

## Install on an offline Windows PC

The GitHub download includes a Windows x64 Python installer, pre-downloaded Python wheels, and Android Platform-Tools (ADB). The target PC does not need Python, pip, ADB, FFmpeg, or internet access.

1. Download the complete repository ZIP on a connected PC and transfer it to the target PC.
2. Extract the folder somewhere writable, such as a folder under your user profile. Avoid `Program Files` because the app writes its captures and database beside the checkout.
3. Keep the `offline` folder and all source files together.
4. Run `setup.bat` once. It creates `.runtime` beside the app and installs dependencies without using the network or requiring administrator privileges.
5. Connect an eligible Android phone with USB debugging enabled and approve the computer's authorization prompt on the phone.
6. Run `run.bat`. It starts the dashboard and the app continues looking for connected phones automatically.

For later launches, run `run.bat` again. `Plant Observatory.vbs` is an alternate launcher for the same checkout-local runtime.

## Test a fresh installation

Run `test.bat` to execute the automated tests using the bundled Python and packages. Tests use an isolated temporary data root and do not rely on a previously generated database, captures, or a connected phone.

## What is included

- Python 3.13 for Windows x64, installed locally in `.runtime`.
- All Python runtime, test, and source-packaging dependencies as local wheels in `offline/wheels`.
- ADB and its supporting files in `offline/platform-tools`.
- OpenCV's bundled FFmpeg libraries for video generation and network-camera compatibility.
- `ptcapture.apk`, the Android capture client installed automatically on first phone use.

An optional system FFmpeg is used when available; video generation falls back to the OpenCV MP4 encoder in the offline Python wheel. No external video tool is installed system-wide or added to the machine's global `PATH`.

## Troubleshooting

- **Missing offline files:** Confirm that the complete `offline` folder was transferred with the source. `setup.bat` reports exactly which asset is missing.
- **Phone not listed:** Enable USB debugging, use a data-capable USB cable, reconnect the phone, and accept its RSA authorization prompt. Verify the phone is in the `device` state with `offline\platform-tools\adb.exe devices`.
- **App does not open:** Run `run.bat` from the checkout to see startup errors. Make sure the folder is writable and that port 5000 is not occupied by another checkout.
- **Move the app:** The runtime, ADB, and FFmpeg paths are resolved relative to the app folder. Move the entire folder as a unit and run `run.bat` again.

## Developer setup

Development can use a standard Python 3.13 x64 virtual environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

The offline bundle is specifically for Windows 10/11 x64. Other operating systems and architectures need their own compatible Python runtime, wheels, and device tools.
