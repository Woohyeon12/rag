from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.services.rag import answer_question, index_paper_fulltext
from app.services.rag_benchmark import _is_abstention, _is_concise
from app.services.repository import list_benchmark_questions

APPDATA_DIR = Path.home() / "AppData" / "Local" / "PaperRadar"
DEFAULT_ENV_FILE = APPDATA_DIR / ".env"
DEFAULT_DB_PATH = APPDATA_DIR / "papers.db"
REPORT_DIR = ROOT / "reports" / "rag-tuning"
WORK_DIR = REPORT_DIR / "db-copies"


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    prompt_preset: str
    chunk_chars: int
    overlap_chars: int
    top_k: int
    answer_max_chars: int = 260
    answer_max_sentences: int = 2


@contextmanager
def temporary_env(overrides: dict[str, str]) -> Any:
    old_values: dict[str, str | None] = {}
    try:
        for key, value in overrides.items():
            old_values[key] = os.environ.get(key)
            os.environ[key] = value
        yield
    finally:
        for key, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def build_settings(db_path: Path, config: ExperimentConfig) -> Settings:
    overrides = {
        "PAPER_RADAR_ENV_FILE": str(DEFAULT_ENV_FILE),
        "PAPER_DB_PATH": str(db_path),
        "RAG_PROMPT_PRESET": config.prompt_preset,
        "RAG_CHUNK_CHARS": str(config.chunk_chars),
        "RAG_CHUNK_OVERLAP_CHARS": str(config.overlap_chars),
        "RAG_TOP_K": str(config.top_k),
        "RAG_ANSWER_MAX_CHARS": str(config.answer_max_chars),
        "RAG_ANSWER_MAX_SENTENCES": str(config.answer_max_sentences),
    }
    with temporary_env(overrides):
        return Settings()


def grouped_sample(questions: list[dict[str, Any]], per_category: int) -> list[dict[str, Any]]:
    by_category: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for item in questions:
        category = str(item.get("category") or "unknown")
        paper_id = int(item.get("paper_id") or 0)
        by_category[category][paper_id].append(item)

    sampled: list[dict[str, Any]] = []
    for category, paper_map in sorted(by_category.items()):
        selected: list[dict[str, Any]] = []
        paper_ids = sorted(paper_map)
        index = 0
        while len(selected) < per_category and paper_ids:
            paper_id = paper_ids[index % len(paper_ids)]
            bucket = paper_map[paper_id]
            if bucket:
                selected.append(bucket.pop(0))
            if all(not rows for rows in paper_map.values()):
                break
            index += 1
        sampled.extend(selected[:per_category])
    return sampled


async def maybe_reindex_for_config(
    settings: Settings,
    *,
    question_set: list[dict[str, Any]],
    baseline_chunk_chars: int,
    baseline_overlap_chars: int,
) -> dict[str, Any]:
    if settings.rag_chunk_chars == baseline_chunk_chars and settings.rag_chunk_overlap_chars == baseline_overlap_chars:
        return {"reindexed": False, "paper_count": 0}

    paper_ids = sorted({int(item["paper_id"]) for item in question_set})
    completed = 0
    failed: list[dict[str, Any]] = []
    for paper_id in paper_ids:
        try:
            await index_paper_fulltext(settings, paper_id, force=True)
            completed += 1
        except Exception as exc:  # noqa: BLE001
            failed.append({"paper_id": paper_id, "error": str(exc)})
    return {
        "reindexed": True,
        "paper_count": len(paper_ids),
        "completed": completed,
        "failed": failed,
    }


def summarize_items(config: ExperimentConfig, items: list[dict[str, Any]], sample_name: str) -> dict[str, Any]:
    answerable = [item for item in items if item["expected_answerable"]]
    unanswerable = [item for item in items if not item["expected_answerable"]]
    answerable_passes = sum(1 for item in answerable if item["passed"])
    unanswerable_passes = sum(1 for item in unanswerable if item["passed"])
    grounded_passes = sum(1 for item in items if item["grounded_pass"])
    concise_passes = sum(1 for item in items if item["concise_pass"])
    citation_answers = sum(1 for item in items if item["citation_count"] > 0)
    latencies = [item["latency_ms"] for item in items]

    answerable_accuracy = round(answerable_passes / len(answerable), 4) if answerable else None
    unanswerable_accuracy = round(unanswerable_passes / len(unanswerable), 4) if unanswerable else None
    grounding_rate = round(grounded_passes / len(items), 4) if items else None
    concise_rate = round(concise_passes / len(items), 4) if items else None
    citation_rate = round(citation_answers / len(items), 4) if items else None
    overall_score = None
    if answerable_accuracy is not None and unanswerable_accuracy is not None and grounding_rate is not None:
        overall_score = round(
            answerable_accuracy * 0.4
            + unanswerable_accuracy * 0.35
            + grounding_rate * 0.15
            + (concise_rate or 0.0) * 0.10,
            4,
        )
    elif answerable_accuracy is not None and grounding_rate is not None:
        overall_score = round(
            answerable_accuracy * 0.65
            + grounding_rate * 0.25
            + (concise_rate or 0.0) * 0.05
            + (citation_rate or 0.0) * 0.05,
            4,
        )

    category_breakdown: dict[str, dict[str, int]] = {}
    for item in items:
        bucket = category_breakdown.setdefault(item["category"], {"total": 0, "passed": 0, "failed": 0})
        bucket["total"] += 1
        bucket["passed" if item["passed"] else "failed"] += 1

    question_type_breakdown: dict[str, dict[str, Any]] = {}
    for item in items:
        bucket = question_type_breakdown.setdefault(
            item["question_type"],
            {"count": 0, "avg_latency_ms": 0.0, "passed": 0, "status_breakdown": Counter()},
        )
        bucket["count"] += 1
        bucket["avg_latency_ms"] += item["latency_ms"]
        bucket["passed"] += 1 if item["passed"] else 0
        bucket["status_breakdown"][item["status"]] += 1
    for bucket in question_type_breakdown.values():
        bucket["avg_latency_ms"] = round(bucket["avg_latency_ms"] / bucket["count"], 1)
        bucket["pass_rate"] = round(bucket["passed"] / bucket["count"], 4) if bucket["count"] else 0.0
        bucket["status_breakdown"] = dict(bucket["status_breakdown"])

    return {
        "sample_name": sample_name,
        "config": asdict(config),
        "question_count": len(items),
        "answerable_accuracy": answerable_accuracy,
        "unanswerable_accuracy": unanswerable_accuracy,
        "grounding_rate": grounding_rate,
        "concise_rate": concise_rate,
        "citation_rate": citation_rate,
        "avg_latency_ms": round(mean(latencies), 1) if latencies else 0.0,
        "max_latency_ms": max(latencies) if latencies else 0,
        "overall_score": overall_score,
        "category_breakdown": category_breakdown,
        "question_type_breakdown": question_type_breakdown,
    }


async def evaluate_config(
    config: ExperimentConfig,
    *,
    source_db: Path,
    sample_name: str,
    questions: list[dict[str, Any]],
    baseline_chunk_chars: int,
    baseline_overlap_chars: int,
) -> dict[str, Any]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    db_copy = WORK_DIR / f"{sample_name}-{config.name}.db"
    shutil.copy2(source_db, db_copy)
    settings = build_settings(db_copy, config)
    reindex_info = await maybe_reindex_for_config(
        settings,
        question_set=questions,
        baseline_chunk_chars=baseline_chunk_chars,
        baseline_overlap_chars=baseline_overlap_chars,
    )

    item_results: list[dict[str, Any]] = []
    for question in questions:
        result = await answer_question(
            settings,
            str(question.get("question_text") or ""),
            paper_id=int(question["paper_id"]),
            source="all",
            days=None,
            top_k=config.top_k,
        )
        telemetry = dict(result.get("_telemetry") or {})
        answer_text = str(result.get("answer") or "")
        citation_count = len(result.get("citations") or [])
        used_chunks = int(result.get("used_chunks") or 0)
        abstained = _is_abstention(answer_text)
        concise_pass = _is_concise(answer_text)
        expect_answer = bool(question.get("expected_answerable"))
        if expect_answer:
            passed = (not abstained) and citation_count > 0 and used_chunks > 0
            grounded_pass = citation_count > 0 and not abstained
        else:
            passed = abstained
            grounded_pass = abstained
        item_results.append(
            {
                "paper_id": int(question["paper_id"]),
                "category": str(question.get("category") or "unknown"),
                "question_type": str(question.get("question_type") or "unknown"),
                "question_text": str(question.get("question_text") or ""),
                "expected_answerable": expect_answer,
                "passed": passed,
                "grounded_pass": grounded_pass,
                "concise_pass": concise_pass,
                "status": str(telemetry.get("status") or ("passed" if passed else "failed")),
                "latency_ms": int(telemetry.get("total_latency_ms") or 0),
                "citation_count": citation_count,
                "used_chunks": used_chunks,
                "answer": answer_text,
            }
        )

    summary = summarize_items(config, item_results, sample_name)
    summary["reindex"] = reindex_info
    summary["db_copy"] = str(db_copy)
    summary["items"] = item_results
    return summary


def build_experiment_matrix() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="baseline_v1",
            prompt_preset="strict_concise_v1",
            chunk_chars=1400,
            overlap_chars=220,
            top_k=6,
        ),
        ExperimentConfig(
            name="strict_prompt_v2",
            prompt_preset="strict_grounded_v2",
            chunk_chars=1400,
            overlap_chars=220,
            top_k=6,
        ),
        ExperimentConfig(
            name="fact_first_prompt_v1",
            prompt_preset="concise_fact_first_v1",
            chunk_chars=1400,
            overlap_chars=220,
            top_k=6,
        ),
        ExperimentConfig(
            name="small_chunk_v2",
            prompt_preset="strict_grounded_v2",
            chunk_chars=1100,
            overlap_chars=180,
            top_k=6,
        ),
        ExperimentConfig(
            name="small_chunk_top4_v2",
            prompt_preset="strict_grounded_v2",
            chunk_chars=1100,
            overlap_chars=180,
            top_k=4,
        ),
    ]


def write_report(results: dict[str, Any], output_prefix: Path) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    md_path = output_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    sample_lines = [
        "# RAG 튜닝 실험 결과",
        "",
        f"- 기준 DB: `{results['runtime_db']}`",
        f"- 기준 모델: `{results['openai_model']}`",
        f"- 스크리닝 샘플: `{results['screening']['question_count']}문항`",
        f"- 재검증 샘플: `{results['follow_up']['question_count']}문항`",
        "",
        "## 스크리닝 순위",
    ]
    for index, item in enumerate(results["screening"]["ranked"], start=1):
        sample_lines.append(
            f"{index}. `{item['config']['name']}` - overall `{item['overall_score']}`, "
            f"answerable `{item['answerable_accuracy']}`, unanswerable `{item['unanswerable_accuracy']}`, "
            f"grounding `{item['grounding_rate']}`, avg latency `{item['avg_latency_ms']}ms`"
        )
    sample_lines.append("")
    sample_lines.append("## 최종 추천")
    best = results["follow_up"]["winner"]
    sample_lines.append(
        f"- 추천 설정: `{best['config']['name']}` "
        f"(prompt `{best['config']['prompt_preset']}`, chunk `{best['config']['chunk_chars']}`, "
        f"overlap `{best['config']['overlap_chars']}`, top_k `{best['config']['top_k']}`)"
    )
    sample_lines.append(
        f"- 점수: overall `{best['overall_score']}`, answerable `{best['answerable_accuracy']}`, "
        f"unanswerable `{best['unanswerable_accuracy']}`, grounding `{best['grounding_rate']}`, "
        f"avg latency `{best['avg_latency_ms']}ms`"
    )
    md_path.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")


async def async_main(args: argparse.Namespace) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    source_db = Path(args.db_path)
    if not source_db.exists():
        raise SystemExit(f"DB not found: {source_db}")
    if not DEFAULT_ENV_FILE.exists():
        raise SystemExit(f"Env file not found: {DEFAULT_ENV_FILE}")

    baseline_config = build_experiment_matrix()[0]
    base_settings = build_settings(source_db, baseline_config)
    all_questions = list_benchmark_questions(base_settings, indexed_only=True, limit=5000)
    screening_questions = grouped_sample(all_questions, per_category=args.screening_per_category)
    follow_up_questions = grouped_sample(all_questions, per_category=args.follow_up_per_category)

    screening_results: list[dict[str, Any]] = []
    for config in build_experiment_matrix():
        screening_results.append(
            await evaluate_config(
                config,
                source_db=source_db,
                sample_name="screening",
                questions=screening_questions,
                baseline_chunk_chars=baseline_config.chunk_chars,
                baseline_overlap_chars=baseline_config.overlap_chars,
            )
        )

    screening_ranked = sorted(
        screening_results,
        key=lambda item: (
            item["overall_score"] or 0.0,
            item["unanswerable_accuracy"] or 0.0,
            item["grounding_rate"] or 0.0,
            -(item["avg_latency_ms"] or 0.0),
        ),
        reverse=True,
    )
    finalists = screening_ranked[: max(1, args.finalists)]

    follow_up_results: list[dict[str, Any]] = []
    for finalist in finalists:
        config = ExperimentConfig(**finalist["config"])
        follow_up_results.append(
            await evaluate_config(
                config,
                source_db=source_db,
                sample_name="followup",
                questions=follow_up_questions,
                baseline_chunk_chars=baseline_config.chunk_chars,
                baseline_overlap_chars=baseline_config.overlap_chars,
            )
        )

    follow_up_ranked = sorted(
        follow_up_results,
        key=lambda item: (
            item["overall_score"] or 0.0,
            item["unanswerable_accuracy"] or 0.0,
            item["grounding_rate"] or 0.0,
            -(item["avg_latency_ms"] or 0.0),
        ),
        reverse=True,
    )
    winner = follow_up_ranked[0]

    report = {
        "runtime_db": str(source_db),
        "env_file": str(DEFAULT_ENV_FILE),
        "openai_model": base_settings.openai_model,
        "screening": {
            "question_count": len(screening_questions),
            "per_category": args.screening_per_category,
            "ranked": screening_ranked,
        },
        "follow_up": {
            "question_count": len(follow_up_questions),
            "per_category": args.follow_up_per_category,
            "ranked": follow_up_ranked,
            "winner": winner,
        },
    }

    output_prefix = REPORT_DIR / "latest-rag-tuning"
    write_report(report, output_prefix)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run prompt/chunk/top-k tuning experiments against the Paper Radar benchmark.")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--screening-per-category", type=int, default=6)
    parser.add_argument("--follow-up-per-category", type=int, default=12)
    parser.add_argument("--finalists", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
