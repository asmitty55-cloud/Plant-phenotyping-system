#!/usr/bin/env python
"""
Start Plant Observatory without a command prompt and open it in an app window.
"""
import os
import json
import shutil
import socket
import subprocess
import sys
import time
import uuid
import urllib.request


ROOT = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:5000/"
HEALTH_URL = f"{URL}api/health"


def server_matches_checkout():
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    expected_app = os.path.realpath(os.path.join(ROOT, "src", "pt", "api", "app.py"))
    expected_id = uuid.uuid5(uuid.NAMESPACE_URL, os.path.normcase(expected_app)).hex
    return payload.get("checkout_id") == expected_id


def port_is_open(host="127.0.0.1", port=5000):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def wait_for_server(timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_is_open() and server_matches_checkout():
            try:
                with urllib.request.urlopen(URL, timeout=2) as response:
                    if response.status == 200:
                        return True
            except OSError:
                pass
        time.sleep(0.5)
    return False


def pythonw_path():
    for exe in python_candidates():
        if python_can_run_observatory(exe):
            candidate = exe.replace("python.exe", "pythonw.exe")
            if os.path.exists(candidate):
                return candidate
            return exe
    return sys.executable


def python_candidates():
    candidates = [
        os.path.join(ROOT, ".runtime", "python.exe"),
        sys.executable,
        os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
        shutil.which("python"),
        shutil.which("py"),
    ]
    seen = set()
    for exe in candidates:
        if not exe or exe in seen:
            continue
        seen.add(exe)
        if os.path.exists(exe) or exe in {"python", "py"}:
            yield exe


def python_can_run_observatory(exe):
    try:
        result = subprocess.run(
            [exe, "-c", "import cv2, flask"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def start_server_if_needed():
    if port_is_open():
        if not server_matches_checkout():
            raise RuntimeError(
                "Port 5000 is serving a different checkout or application. "
                "Close that server before launching this checkout."
            )
        return

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NO_WINDOW

    subprocess.Popen(
        [pythonw_path(), os.path.join(ROOT, "main.py")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )


def browser_candidates():
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    return [
        os.path.join(program_files, "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(program_files_x86, "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(local_app_data, "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(program_files, "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(program_files_x86, "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(local_app_data, "Google", "Chrome", "Application", "chrome.exe"),
    ]


def open_app_window():
    profile_dir = os.path.join(ROOT, ".observatory-browser")
    for browser in browser_candidates():
        if os.path.exists(browser):
            subprocess.Popen(
                [
                    browser,
                    f"--app={URL}",
                    "--new-window",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
            return

    import webbrowser
    webbrowser.open(URL)


def main():
    try:
        start_server_if_needed()
    except RuntimeError as exc:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, str(exc), "Plant Observatory", 0x10)
        else:
            print(exc, file=sys.stderr)
        return 1
    if wait_for_server():
        open_app_window()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
