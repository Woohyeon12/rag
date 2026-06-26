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
    parser.add_argument("--batch-size", type=int, default=50)
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    _configure_environment(args.db_path, args.env_file)

    from app.config import Settings
    from app.data.handwritten_benchmark_bank import HANDWRITTEN_BENCHMARK_QUESTIONS
    from app.db import init_db
    from app.services.benchmark_questions import generate_benchmark_question_sets
    from app.services.repository import benchmark_question_stats

    settings = Settings()
    init_db(settings.database_path)

    paper_ids = sorted(HANDWRITTEN_BENCHMARK_QUESTIONS)
    result = await generate_benchmark_question_sets(
        settings,
        target_papers=len(paper_ids),
        batch_size=max(args.batch_size, len(paper_ids)),
        force=True,
        paper_ids=paper_ids,
    )
    payload = {
        "database_path": str(settings.database_path),
        "env_file": os.getenv("PAPER_RADAR_ENV_FILE"),
        "paper_count": len(paper_ids),
        "paper_ids": paper_ids,
        "result": result,
        "status": benchmark_question_stats(settings, target_papers=len(paper_ids)),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
