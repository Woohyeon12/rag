from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_runtime_paths() -> None:
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return
    runtime_dir = Path(local_app_data) / "PaperRadar"
    env_path = runtime_dir / ".env"
    db_path = runtime_dir / "papers.db"
    if env_path.exists() and not os.environ.get("PAPER_RADAR_ENV_FILE"):
        os.environ["PAPER_RADAR_ENV_FILE"] = str(env_path)
    if db_path.exists() and not os.environ.get("PAPER_DB_PATH"):
        os.environ["PAPER_DB_PATH"] = str(db_path)


_configure_runtime_paths()

from app.config import Settings
from app.services.helpers import normalize_space
from app.services.repository import list_benchmark_questions, list_chunk_embeddings_for_search
from app.services.vector_search import cosine_similarity, embed_texts


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return min(values)
    if q >= 100:
        return max(values)
    ordered = sorted(values)
    index = (len(ordered) - 1) * (q / 100.0)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    lower_value = ordered[lower]
    upper_value = ordered[upper]
    fraction = index - lower
    return lower_value + (upper_value - lower_value) * fraction


def _score_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "min": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "min": round(min(values), 4),
        "mean": round(mean(values), 4),
        "p50": round(_percentile(values, 50), 4),
        "p95": round(_percentile(values, 95), 4),
        "p99": round(_percentile(values, 99), 4),
        "max": round(max(values), 4),
    }


def _markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Benchmark Question Similarity Distribution")
    lines.append("")
    lines.append(
        "These stats compare each benchmark question against the indexed full-text chunks "
        "of its own target paper."
    )
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(f"- Papers: {payload['paper_count']}")
    lines.append(f"- Questions: {payload['question_count']}")
    lines.append(f"- Backend key: `{payload['backend_key']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    overall = payload["overall"]
    lines.append(
        "| Feature | Min | Mean | P50 | P95 | P99 | Max |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for key in ("top1_similarity", "top3_mean_similarity", "all_chunk_mean_similarity"):
        stats = overall[key]
        label = key.replace("_", " ")
        lines.append(
            f"| {label} | {stats['min']:.4f} | {stats['mean']:.4f} | {stats['p50']:.4f} | "
            f"{stats['p95']:.4f} | {stats['p99']:.4f} | {stats['max']:.4f} |"
        )
    lines.append("")
    lines.append("## By Category")
    lines.append("")
    lines.append("| Category | N | Top1 mean | Top1 p95 | Top1 p99 | Top1 min | Top1 max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for category, item in payload["by_category"].items():
        stats = item["top1_similarity"]
        lines.append(
            f"| {category} | {item['question_count']} | {stats['mean']:.4f} | {stats['p95']:.4f} | "
            f"{stats['p99']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- `top1 similarity`: best-matching chunk score for each question")
    lines.append("- `top3 mean similarity`: average score of the top 3 matching chunks")
    lines.append("- `all chunk mean similarity`: average score across all chunks of the target paper")
    return "\n".join(lines)


async def _run() -> dict[str, Any]:
    settings = Settings()
    questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    if not questions:
        raise SystemExit("No indexed benchmark questions found.")

    cleaned_questions = [
        {**item, "question_text": normalize_space(str(item.get("question_text") or ""))}
        for item in questions
        if normalize_space(str(item.get("question_text") or ""))
    ]
    if not cleaned_questions:
        raise SystemExit("No usable benchmark question text found.")

    backend_key, _, _, vectors = await embed_texts(
        settings,
        [str(item["question_text"]) for item in cleaned_questions],
    )

    chunk_vectors_by_paper: dict[int, list[list[float]]] = {}
    for paper_id in sorted({int(item["paper_id"]) for item in cleaned_questions}):
        candidates = list_chunk_embeddings_for_search(
            settings,
            backend_key,
            paper_id=paper_id,
            source="all",
            days=None,
            limit=5000,
            sort="recent",
        )
        vectors_for_paper = [list(item.get("vector") or []) for item in candidates if item.get("vector")]
        if not vectors_for_paper:
            continue
        chunk_vectors_by_paper[paper_id] = vectors_for_paper

    top1_scores: list[float] = []
    top3_mean_scores: list[float] = []
    all_chunk_mean_scores: list[float] = []
    by_category_top1: dict[str, list[float]] = defaultdict(list)
    by_category_top3: dict[str, list[float]] = defaultdict(list)
    by_category_mean: dict[str, list[float]] = defaultdict(list)
    skipped = 0

    for item, query_vector in zip(cleaned_questions, vectors):
        paper_id = int(item["paper_id"])
        paper_vectors = chunk_vectors_by_paper.get(paper_id)
        if not paper_vectors:
            skipped += 1
            continue
        scores = [cosine_similarity(query_vector, chunk_vector) for chunk_vector in paper_vectors]
        if not scores:
            skipped += 1
            continue
        ordered = sorted(scores, reverse=True)
        top1 = ordered[0]
        top3_mean = mean(ordered[: min(3, len(ordered))])
        score_mean = mean(scores)
        top1_scores.append(top1)
        top3_mean_scores.append(top3_mean)
        all_chunk_mean_scores.append(score_mean)
        category = str(item.get("category") or "uncategorized")
        by_category_top1[category].append(top1)
        by_category_top3[category].append(top3_mean)
        by_category_mean[category].append(score_mean)

    by_category: dict[str, Any] = {}
    for category in sorted(by_category_top1):
        by_category[category] = {
            "question_count": len(by_category_top1[category]),
            "top1_similarity": _score_stats(by_category_top1[category]),
            "top3_mean_similarity": _score_stats(by_category_top3[category]),
            "all_chunk_mean_similarity": _score_stats(by_category_mean[category]),
        }

    return {
        "database_path": str(settings.database_path),
        "backend_key": backend_key,
        "paper_count": len(chunk_vectors_by_paper),
        "question_count": len(top1_scores),
        "skipped_questions": skipped,
        "overall": {
            "top1_similarity": _score_stats(top1_scores),
            "top3_mean_similarity": _score_stats(top3_mean_scores),
            "all_chunk_mean_similarity": _score_stats(all_chunk_mean_scores),
        },
        "by_category": by_category,
    }


def main() -> None:
    payload = asyncio.run(_run())
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "similarity-distribution-latest.json"
    md_path = reports_dir / "similarity-distribution-latest.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    print(f"saved {json_path}")
    print(f"saved {md_path}")
    print(json.dumps(payload["overall"]["top1_similarity"], ensure_ascii=False))


if __name__ == "__main__":
    main()
