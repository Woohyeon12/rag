from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


APP_NAME = "Paper Radar"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
PORT_SCAN_ATTEMPTS = 20


def bundle_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def runtime_dir() -> Path:
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "PaperRadar"
    return Path.home() / ".paper-radar"


def state_file() -> Path:
    return runtime_dir() / "server-state.json"


def env_file() -> Path:
    return runtime_dir() / ".env"


def log_file() -> Path:
    return runtime_dir() / "paper-radar.log"


def db_file() -> Path:
    return runtime_dir() / "papers.db"


def ensure_runtime_dir() -> None:
    runtime_dir().mkdir(parents=True, exist_ok=True)


def append_log(message: str) -> None:
    ensure_runtime_dir()
    with open(log_file(), "a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def ensure_env_file() -> None:
    ensure_runtime_dir()
    destination = env_file()
    if destination.exists():
        return
    source = bundle_dir() / ".env.example"
    if source.exists():
        shutil.copyfile(source, destination)
    else:
        destination.write_text("OPENAI_API_KEY=\n", encoding="utf-8")


def load_state() -> dict[str, object]:
    path = state_file()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict[str, object]) -> None:
    ensure_runtime_dir()
    state_file().write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def remove_state() -> None:
    try:
        state_file().unlink()
    except OSError:
        pass


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.35)
        return sock.connect_ex((host, port)) == 0


def health_url(host: str, port: int) -> str:
    return f"http://{host}:{port}/api/health"


def is_ready(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(health_url(host, port), timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError):
        return False
    return bool(payload.get("ok")) and payload.get("app") == APP_NAME


def find_existing_server_port(host: str) -> int | None:
    state = load_state()
    recorded_port = state.get("port")
    if isinstance(recorded_port, int) and is_ready(host, recorded_port):
        return recorded_port

    for port in range(DEFAULT_PORT, DEFAULT_PORT + PORT_SCAN_ATTEMPTS):
        if is_ready(host, port):
            return port
    return None


def find_free_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + PORT_SCAN_ATTEMPTS):
        if not is_port_open(host, port):
            return port
    raise RuntimeError("No available local port was found.")


def wait_until_ready(host: str, port: int, timeout_seconds: float = 35.0) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if is_ready(host, port):
            return True
        time.sleep(0.5)
    return False


def open_browser(host: str, port: int) -> None:
    webbrowser.open(f"http://{host}:{port}")


def stop_server() -> int:
    state = load_state()
    pid = state.get("pid")
    if not isinstance(pid, int):
        print("No Paper Radar server was recorded.")
        return 0

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        os.kill(pid, 15)

    remove_state()
    print(f"Stopped Paper Radar process {pid}.")
    return 0


def run_server(host: str, port: int) -> int:
    ensure_runtime_dir()
    ensure_env_file()
    os.environ["PAPER_RADAR_ENV_FILE"] = str(env_file())
    os.environ["PAPER_DB_PATH"] = str(db_file())
    save_state({"pid": os.getpid(), "port": port, "host": host, "started_at": time.time()})

    try:
        import uvicorn
        from app.main import app

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            handlers=[logging.FileHandler(log_file(), encoding="utf-8")],
            force=True,
        )
        append_log(f"State saved for pid={os.getpid()} port={port}")
        append_log(f"Starting server on http://{host}:{port}")
        # The packaged desktop build runs without a console, so disable
        # uvicorn's default logging config that expects stdout/stderr streams.
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        append_log(f"Server loop returned for pid={os.getpid()} port={port}")
    except Exception:
        append_log(traceback.format_exc())
        raise
    finally:
        current = load_state()
        if current.get("pid") == os.getpid():
            append_log(f"Removing state for pid={os.getpid()} port={port}")
            remove_state()
    return 0


def open_browser_when_ready(host: str, port: int) -> None:
    if wait_until_ready(host, port, timeout_seconds=35.0):
        open_browser(host, port)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    try:
        if args.stop:
            return stop_server()

        if args.serve:
            return run_server(args.host, args.port)

        ensure_runtime_dir()
        ensure_env_file()

        existing_port = find_existing_server_port(args.host)
        if existing_port is not None:
            if not args.no_browser:
                open_browser(args.host, existing_port)
            print(f"{APP_NAME} is already running at http://{args.host}:{existing_port}")
            return 0

        port = find_free_port(args.host, args.port)
        if not args.no_browser:
            threading.Thread(target=open_browser_when_ready, args=(args.host, port), daemon=True).start()
        return run_server(args.host, port)
    except Exception:
        append_log(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
