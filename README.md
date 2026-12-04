# Plant Phenotyping System

Plant Observatory captures images from supported Android phones over ADB and analyzes plant growth. The Windows download is designed to be copied to a PC and installed without an internet connection.

## Windows 10/11 offline install

1. On a PC with internet, download the repository using **Code → Download ZIP** (or clone it with Git).
2. Copy the complete folder to the offline PC. Keep the `offline` folder beside `setup.bat` and `run.bat`.
3. Double-click `setup.bat`. It installs the bundled Python runtime into `.runtime` and installs all packages from the local wheelhouse. No administrator access or internet connection is required.
4. Connect an eligible Android phone with USB debugging enabled and approve its ADB authorization prompt.
5. Double-click `run.bat`. The dashboard opens in an app window; the background capture service continues to detect and handle connected phones.

Run `test.bat` to execute the test suite against a temporary data directory without needing a phone or pre-existing database. This does not add demo photos or a demo database to the download.

## Portable layout

- `offline/python/`: Windows x64 Python installer.
- `offline/wheels/`: Python packages used by the app, tests, and source packaging.
- `offline/platform-tools/`: Android Debug Bridge and its required files.
- Video creation uses the FFmpeg libraries included with the bundled OpenCV wheel; a separately installed FFmpeg is optional.
- `ptcapture.apk`: the Android capture client installed automatically on first use.
- `.runtime/`: installed locally by `setup.bat`; not committed.
- `configs/`, `src/`, `images/`: application code and default configuration/resources.
- `captures/`, `videos/`, `debug/`, and the local database: created as the app runs and not distributed as sample data.

The offline bundle targets Windows 10/11 x64. Keep the complete `offline` directory with the source folder. The repository download is larger than a source-only project because it contains native runtime and package files.

See [INSTALL_GUIDE.md](INSTALL_GUIDE.md) for troubleshooting and [DEVELOPMENT.md](DEVELOPMENT.md) for developer setup.

The OpenCV wheel includes its third-party license notices, including the license for its FFmpeg libraries.
