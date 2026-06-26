from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_DIR / ".runtime"
STATE_FILE = RUNTIME_DIR / "paper_radar_state.json"
LOG_FILE = RUNTIME_DIR / "paper_radar.log"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
PORT_SCAN_ATTEMPTS = 20


def ensure_runtime_dir() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def ensure_env_file() -> None:
    env_path = PROJECT_DIR / ".env"
    env_example_path = PROJECT_DIR / ".env.example"
    if not env_path.exists() and env_example_path.exists():
        shutil.copyfile(env_example_path, env_path)


def load_state() -> dict[str, object]:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict[str, object]) -> None:
    ensure_runtime_dir()
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.35)
        return sock.connect_ex((host, port)) == 0


def is_paper_radar_ready(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError):
        return False
    return bool(payload.get("ok")) and payload.get("app") == "Paper Radar"


def find_existing_server_port(host: str) -> int | None:
    state = load_state()
    recorded_port = state.get("port")
    if isinstance(recorded_port, int) and is_paper_radar_ready(host, recorded_port):
        return recorded_port

    for port in range(DEFAULT_PORT, DEFAULT_PORT + PORT_SCAN_ATTEMPTS):
        if is_paper_radar_ready(host, port):
            return port
    return None


def find_free_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + PORT_SCAN_ATTEMPTS):
        if not is_port_open(host, port):
            return port
    raise RuntimeError("사용 가능한 포트를 찾지 못했습니다.")


def ensure_venv() -> Path:
    venv_python = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists():
        return venv_python

    subprocess.run([sys.executable, "-m", "venv", ".venv"], cwd=PROJECT_DIR, check=True)
    return venv_python


def ensure_requirements(venv_python: Path) -> None:
    requirements_path = PROJECT_DIR / "requirements.txt"
    stamp_path = RUNTIME_DIR / "requirements.stamp"
    requirements_text = requirements_path.read_text(encoding="utf-8")
    if stamp_path.exists() and stamp_path.read_text(encoding="utf-8") == requirements_text:
        return

    subprocess.run([str(venv_python), "-m", "pip", "install", "-r", "requirements.txt"], cwd=PROJECT_DIR, check=True)
    stamp_path.write_text(requirements_text, encoding="utf-8")


def start_server(host: str, port: int, venv_python: Path) -> subprocess.Popen[bytes]:
    ensure_runtime_dir()
    log_handle = open(LOG_FILE, "ab")
    creationflags = 0
    popen_kwargs: dict[str, object] = {
        "cwd": str(PROJECT_DIR),
        "stdout": log_handle,
        "stderr": log_handle,
        "stdin": subprocess.DEVNULL,
    }

    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(
        [
            str(venv_python),
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        **popen_kwargs,
    )
    save_state({"pid": process.pid, "port": port, "host": host, "started_at": time.time()})
    return process


def wait_until_ready(host: str, port: int, timeout_seconds: float = 35.0) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if is_paper_radar_ready(host, port):
            return True
        time.sleep(0.5)
    return False


def open_browser(host: str, port: int) -> None:
    webbrowser.open(f"http://{host}:{port}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    ensure_runtime_dir()
    ensure_env_file()

    existing_port = find_existing_server_port(args.host)
    if existing_port is not None:
        if not args.no_browser:
            open_browser(args.host, existing_port)
        print(f"Paper Radar is already running at http://{args.host}:{existing_port}")
        return 0

    venv_python = ensure_venv()
    ensure_requirements(venv_python)
    port = find_free_port(args.host, args.port)
    start_server(args.host, port, venv_python)
    if not wait_until_ready(args.host, port):
        print(f"Paper Radar server failed to start. Check log: {LOG_FILE}")
        return 1

    if not args.no_browser:
        open_browser(args.host, port)
    print(f"Paper Radar is ready at http://{args.host}:{port}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

