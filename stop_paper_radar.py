from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
STATE_FILE = PROJECT_DIR / ".runtime" / "paper_radar_state.json"


def load_state() -> dict[str, object]:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def stop_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        os.kill(pid, 15)


def main() -> int:
    state = load_state()
    pid = state.get("pid")
    if not isinstance(pid, int):
        print("No running Paper Radar server was recorded.")
        return 0

    stop_pid(pid)
    try:
        STATE_FILE.unlink()
    except OSError:
        pass
    print(f"Stopped Paper Radar process {pid}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

