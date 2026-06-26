from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "Paper Radar"
DIST_ROOT = ROOT / "dist"
DIST_DIR = DIST_ROOT / PACKAGE_NAME
BUILD_ROOT = ROOT / "build"
STAGING_ROOT = BUILD_ROOT / "package-staging"
STAGING_DIST_ROOT = STAGING_ROOT / "dist"
STAGING_BUILD_ROOT = STAGING_ROOT / "work"
ASSETS_DIR = ROOT / "assets"
ICON_PATH = ASSETS_DIR / "paper-radar-icon.ico"


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def ensure_packaging_tools() -> None:
    # Avoid repeated network installs when the current virtualenv already has
    # the runtime and packaging dependencies we need.
    needs_app_requirements = any(not module_available(name) for name in ("fastapi", "uvicorn"))
    needs_packaging_requirements = not module_available("PyInstaller")

    if needs_app_requirements:
        run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    if needs_packaging_requirements:
        run([sys.executable, "-m", "pip", "install", "-r", "requirements-packaging.txt"])


def ensure_icon() -> None:
    if ICON_PATH.exists():
        return
    run([sys.executable, "tools/generate_icon_assets.py"])


def clean_staging() -> None:
    shutil.rmtree(STAGING_ROOT, ignore_errors=True)


def build() -> Path:
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath",
            str(STAGING_DIST_ROOT),
            "--workpath",
            str(STAGING_BUILD_ROOT),
            "Paper Radar.spec",
        ]
    )
    return STAGING_DIST_ROOT / PACKAGE_NAME


def write_support_files(package_dir: Path) -> None:
    start_cmd = package_dir / "Open Paper Radar.cmd"
    stop_cmd = package_dir / "Stop Paper Radar.cmd"
    readme = package_dir / "PACKAGE-README.txt"

    start_cmd.write_text(
        '@echo off\ncd /d "%~dp0"\nstart "" "Paper Radar.exe"\n',
        encoding="utf-8",
    )
    stop_cmd.write_text(
        '@echo off\ncd /d "%~dp0"\nstart "" "Paper Radar.exe" --stop\n',
        encoding="utf-8",
    )
    readme.write_text(
        dedent(
            """
            Paper Radar 실행 안내

            1. 'Paper Radar.exe'를 더블클릭하면 UI가 바로 열립니다.
            2. 바로가기를 따로 쓰고 싶으면 'Open Paper Radar.cmd'를 실행하세요.
            3. 백그라운드 서버를 종료하려면 'Stop Paper Radar.cmd'를 실행하세요.
            4. 실행 데이터는 %LOCALAPPDATA%\\PaperRadar 아래에 저장됩니다.
            5. OpenAI 요약, 임베딩, RAG 응답을 쓰려면 %LOCALAPPDATA%\\PaperRadar\\.env에 OPENAI_API_KEY를 넣으세요.
            6. 본문 질문답변을 쓰려면 먼저 논문 카드에서 '본문 인덱싱'을 실행한 뒤 질문하세요.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def timestamped_package_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return DIST_ROOT / f"{PACKAGE_NAME} {stamp}"


def write_dist_root_launchers(latest_dir: Path) -> None:
    open_cmd = DIST_ROOT / "Open Latest Paper Radar.cmd"
    stop_cmd = DIST_ROOT / "Stop Latest Paper Radar.cmd"
    latest_txt = DIST_ROOT / "Latest Package.txt"

    open_cmd.write_text(
        dedent(
            r"""
            @echo off
            setlocal
            cd /d "%~dp0"

            for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command ^
              "$latest = Get-ChildItem -LiteralPath '.' -Directory | Where-Object { $_.Name -like 'Paper Radar*' -and (Test-Path (Join-Path $_.FullName 'Paper Radar.exe')) } | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName; if ($latest) { Write-Output $latest }"`) do set "LATEST_DIR=%%~I"

            if not defined LATEST_DIR (
                echo Latest Paper Radar package not found.
                exit /b 1
            )

            start "" "%LATEST_DIR%\Paper Radar.exe"
            endlocal
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    stop_cmd.write_text(
        dedent(
            r"""
            @echo off
            setlocal
            cd /d "%~dp0"

            for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command ^
              "$latest = Get-ChildItem -LiteralPath '.' -Directory | Where-Object { $_.Name -like 'Paper Radar*' -and (Test-Path (Join-Path $_.FullName 'Paper Radar.exe')) } | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName; if ($latest) { Write-Output $latest }"`) do set "LATEST_DIR=%%~I"

            if not defined LATEST_DIR (
                echo Latest Paper Radar package not found.
                exit /b 1
            )

            start "" "%LATEST_DIR%\Paper Radar.exe" --stop
            endlocal
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    latest_txt.write_text(str(latest_dir / "Paper Radar.exe"), encoding="utf-8")


def publish_package(stage_dir: Path) -> Path:
    DIST_ROOT.mkdir(parents=True, exist_ok=True)

    if not DIST_DIR.exists():
        shutil.move(str(stage_dir), str(DIST_DIR))
        return DIST_DIR

    backup_dir = DIST_ROOT / f"{PACKAGE_NAME}.previous-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    try:
        DIST_DIR.rename(backup_dir)
    except OSError:
        fallback_dir = timestamped_package_dir()
        shutil.move(str(stage_dir), str(fallback_dir))
        print(
            f"Existing package is in use, so the new build was written to: {fallback_dir}",
            file=sys.stderr,
        )
        return fallback_dir

    try:
        shutil.move(str(stage_dir), str(DIST_DIR))
    except OSError:
        if backup_dir.exists() and not DIST_DIR.exists():
            backup_dir.rename(DIST_DIR)
        raise

    shutil.rmtree(backup_dir, ignore_errors=True)
    return DIST_DIR


def main() -> int:
    ensure_packaging_tools()
    ensure_icon()
    clean_staging()
    stage_dir = build()
    write_support_files(stage_dir)
    final_dir = publish_package(stage_dir)
    write_dist_root_launchers(final_dir)
    print(final_dir / "Paper Radar.exe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
