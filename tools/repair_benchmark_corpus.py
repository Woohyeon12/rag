from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RECOVERABLE_PDF_URLS = {
    141: "https://www.ijraset.com/best-journal/securepath-an-aipowered-companion-for-realtime-personal-safety",
    142: "https://www.ijraset.com/best-journal/facial-emotion-based-song-recommendation-system-260",
    143: "https://www.ijraset.com/best-journal/employee-churn-prediction-platform-a-cloud-native-hr-analytics-system-with-generative-ai-driven-retention-strategies-and-exit-interview-simulation",
    144: "https://ijcsmc.com/docs/papers/April2026/V15I4202633.pdf",
    145: "https://www.ijraset.com/best-journal/smart-diabetes-risk-detection-system-using-machine-learning-and-health-behavior-analysis",
    147: "https://www.ijraset.com/best-journal/students-dropout-prediction-based-on-their-previous-score-using-various-machine-learning-algorithms",
    148: "https://www.ijraset.com/best-journal/lexi-read",
    149: "https://www.ijraset.com/best-journal/reasoning-in-artificial-intelligence-foundations-challenges-and-research-directions",
    150: "https://www.ijraset.com/best-journal/adaptive-llvm-based-code-obfuscation-using-a-random-forest-selection-framework",
    151: "https://www.ijraset.com/best-journal/aibased-phishing-detection-system",
    152: "https://www.ijraset.com/best-journal/salesforgeproduct-sales-analytics-and-demand",
    154: "https://www.ijraset.com/best-journal/analysis-and-design-of-traffic-signals-at-mudal-titta-road-junction-used-ai-technology",
    155: "https://www.ijraset.com/best-journal/autonomous-olfactory-canine-robot",
    156: "https://www.ijraset.com/best-journal/forecasting-influenza-like-illness-ili-cases-using-machine-learning-models",
    157: "https://www.ijraset.com/best-journal/aqi-researchpaper",
    158: "https://www.ijraset.com/best-journal/online-book-store-system",
    160: "https://www.ijraset.com/best-journal/tourguideai-an-aibased-tourism-planner-and-recommendation-tool",
    163: "https://www.ijraset.com/best-journal/smart-maternal-and-child-health-monitoring-system-using-iot-and-machine-learning",
    165: "https://www.ijraset.com/best-journal/phishing-website-detection-using-machine-learning-485",
    166: "https://www.ijraset.com/best-journal/hirevision.ai-an-intelligent-aidriven-platform-for-automated-interview-preparation-and-candidate-performance-analysis-",
    167: "https://www.ijraset.com/best-journal/contextual-fake-review-detection-in-ecommerce-using-bidirectional-lstm-and-word-embeddings",
    168: "https://www.ijraset.com/best-journal/ai-fake-news-detection-system",
    169: "https://www.ijraset.com/best-journal/smartfaqengine",
    170: "https://www.ijraset.com/best-journal/fraudguard-efficient-predictive-modelling-for-financial-fraud-detection",
}

UNRECOVERABLE_PAPER_IDS = [98, 153, 161, 164]
REPLACEMENT_PAPER_IDS = [249, 258, 262, 266]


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
    parser.add_argument("--skip-index", action="store_true")
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    _configure_environment(args.db_path, args.env_file)

    from app.config import Settings
    from app.data.handwritten_benchmark_replacements import HANDWRITTEN_BENCHMARK_REPLACEMENTS
    from app.db import get_connection, init_db
    from app.services.benchmark_questions import _build_handwritten_question_pack  # noqa: SLF001
    from app.services.rag import index_paper_fulltext
    from app.services.repository import benchmark_question_stats, get_paper, save_benchmark_question_set, save_paper

    settings = Settings()
    init_db(settings.database_path)

    recovery_results: list[dict[str, object]] = []
    for paper_id, pdf_url in RECOVERABLE_PDF_URLS.items():
        paper = get_paper(settings, paper_id)
        if not paper:
            recovery_results.append({"paper_id": paper_id, "status": "missing_paper"})
            continue
        paper["pdf_url"] = pdf_url
        save_paper(settings, paper)
        result: dict[str, object] = {"paper_id": paper_id, "status": "pdf_recovered"}
        if not args.skip_index:
            try:
                payload = await index_paper_fulltext(settings, paper_id, force=True)
                result.update(
                    {
                        "status": "indexed",
                        "chunk_count": payload.get("chunk_count"),
                        "page_count": payload.get("page_count"),
                    }
                )
            except Exception as exc:  # pragma: no cover - runtime operation
                result.update({"status": "index_failed", "error": str(exc)})
        recovery_results.append(result)

    with get_connection(settings.database_path) as conn:
        placeholder_sql = ", ".join("?" for _ in UNRECOVERABLE_PAPER_IDS)
        set_rows = conn.execute(
            f"SELECT id, paper_id FROM benchmark_question_sets WHERE paper_id IN ({placeholder_sql})",
            UNRECOVERABLE_PAPER_IDS,
        ).fetchall()
        deleted_set_ids = [int(row["id"]) for row in set_rows]
        if deleted_set_ids:
            set_placeholder_sql = ", ".join("?" for _ in deleted_set_ids)
            conn.execute(
                f"DELETE FROM benchmark_questions WHERE question_set_id IN ({set_placeholder_sql})",
                deleted_set_ids,
            )
            conn.execute(
                f"DELETE FROM benchmark_question_sets WHERE id IN ({set_placeholder_sql})",
                deleted_set_ids,
            )

    replacement_results: list[dict[str, object]] = []
    for paper_id in REPLACEMENT_PAPER_IDS:
        if paper_id not in HANDWRITTEN_BENCHMARK_REPLACEMENTS:
            replacement_results.append({"paper_id": paper_id, "status": "missing_replacement_questions"})
            continue
        questions = _build_handwritten_question_pack(paper_id)
        save_benchmark_question_set(
            settings,
            paper_id,
            status="completed",
            generation_version="codex-handwritten-replacement-v1",
            generator_model="codex-handwritten-replacement-v1",
            source_basis="codex-handwritten-replacement",
            questions=questions,
        )
        replacement_results.append(
            {
                "paper_id": paper_id,
                "status": "replaced",
                "question_count": len(questions),
            }
        )

    payload = {
        "database_path": str(settings.database_path),
        "recovered_count": len(RECOVERABLE_PDF_URLS),
        "unrecoverable_paper_ids": UNRECOVERABLE_PAPER_IDS,
        "replacement_paper_ids": REPLACEMENT_PAPER_IDS,
        "recovery_results": recovery_results,
        "replacement_results": replacement_results,
        "benchmark_status": benchmark_question_stats(settings, target_papers=50),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
