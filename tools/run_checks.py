from __future__ import annotations

import compileall
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_python_compile_check() -> None:
    ok = compileall.compile_dir(ROOT / "app", quiet=1)
    if not ok:
        raise SystemExit("Python compile check failed.")
    print("OK: python compile check")


def run_js_syntax_check() -> None:
    result = subprocess.run(
        ["node", "--check", str(ROOT / "app" / "static" / "app.js")],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip())
        raise SystemExit("JavaScript syntax check failed.")
    print("OK: javascript syntax check")


def run_api_smoke_tests() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    paths = [
        "/",
        "/api/dashboard",
        "/api/scheduler",
        "/api/vector/status",
        "/api/benchmark/status",
        "/api/benchmark/evaluations",
        "/api/rag/status",
    ]
    with TestClient(app) as client:
        for path in paths:
            response = client.get(path)
            if response.status_code != 200:
                raise SystemExit(f"Smoke test failed for {path}: {response.status_code}")
            print(f"OK: {path} -> 200")


def main() -> int:
    run_python_compile_check()
    run_js_syntax_check()
    run_api_smoke_tests()
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
