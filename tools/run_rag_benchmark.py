from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _runtime_dir() -> Path | None:
    local_app_data = os.getenv("LOCALAPPDATA")
    if not local_app_data:
        return None
    path = Path(local_app_data) / "PaperRadar"
    return path if path.exists() else None


def _configure_environment(db_path: str | None, env_file: str | None) -> None:
    runtime_dir = _runtime_dir()

    resolved_env = Path(env_file).expanduser().resolve() if env_file else None
    if resolved_env is None and runtime_dir:
        candidate = runtime_dir / ".env"
        if candidate.exists():
            resolved_env = candidate
    if resolved_env is None:
        resolved_env = ROOT / ".env"
    os.environ["PAPER_RADAR_ENV_FILE"] = str(resolved_env)

    resolved_db = Path(db_path).expanduser().resolve() if db_path else None
    if resolved_db is None and runtime_dir:
        candidate = runtime_dir / "papers.db"
        if candidate.exists():
            resolved_db = candidate
    if resolved_db is None:
        resolved_db = ROOT / "papers.db"
    os.environ["PAPER_DB_PATH"] = str(resolved_db)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path")
    parser.add_argument("--env-file")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--paper-id", type=int)
    parser.add_argument("--category", choices=("summary_core", "related_but_irrelevant", "industry_application"))
    parser.add_argument("--expected-answerable", choices=("true", "false"))
    parser.add_argument("--indexed-only", action="store_true", default=False)
    parser.add_argument("--top-k", type=int, default=None)
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    _configure_environment(args.db_path, args.env_file)

    from app.config import Settings
    from app.db import init_db
    from app.services.rag_benchmark import run_rag_benchmark

    settings = Settings()
    init_db(settings.database_path)

    expected_answerable = None
    if args.expected_answerable == "true":
        expected_answerable = True
    elif args.expected_answerable == "false":
        expected_answerable = False

    result = await run_rag_benchmark(
        settings,
        limit=args.limit,
        paper_id=args.paper_id,
        category=args.category,
        expected_answerable=expected_answerable,
        indexed_only=args.indexed_only,
        top_k=args.top_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
