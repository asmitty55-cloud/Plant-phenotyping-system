# Offline Windows x64 assets

These are runtime assets, not generated user data. Keep them with the checkout when copying the app to an offline PC.

| Asset | Version/source | License or notice |
|---|---|---|
| `python/python-3.13.17-amd64.exe` | Python.org, CPython 3.13.17 Windows x64 installer | Python Software Foundation License, bundled in installer |
| `wheels/` | PyPI runtime, test, and build wheels for CPython 3.13, Windows x64 | Each wheel includes its package license metadata |
| `platform-tools/` | Google Android SDK Platform-Tools for Windows, including ADB | `platform-tools/NOTICE.txt` |
| `wheels/opencv_python-*.whl` | OpenCV Python wheel; contains the FFmpeg libraries used by OpenCV video I/O | Wheel includes `LICENSE.txt` and `LICENSE-3RD-PARTY.txt`, including FFmpeg's LGPL notice |

No separate FFmpeg executable is included. Video generation uses OpenCV's MP4 encoder from the offline wheelhouse; if a system FFmpeg is already available, the app may use it for timelapse rendering and network-camera capture.

The wheelhouse is specifically for Python 3.13 on Windows x64. Regenerate it when changing `requirements.txt`, `requirements-test.txt`, or `requirements-build.txt`; do not replace it with a wheelhouse for the maintainer's active Python version. Retain the license and third-party notice files distributed inside each wheel.
