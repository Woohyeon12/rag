from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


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
from app.services.rag import answer_question
from app.services.rag_benchmark import _is_abstention, _is_concise
from app.services.repository import list_benchmark_questions


REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_PROMPT_PRESET = "strict_concise_v1"
DEFAULT_OUTPUT_PREFIX = "exp1-topk-sample-8-12-16"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--prompt-preset", default=DEFAULT_PROMPT_PRESET)
    parser.add_argument("--top-k-values", default="8,12,16")
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    return parser.parse_args()


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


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


def _axis_metrics(summary: dict[str, Any]) -> dict[str, float]:
    breakdown = summary["category_breakdown"]
    summary_core = breakdown.get("summary_core") or {}
    industry_application = breakdown.get("industry_application") or {}
    related_irrelevant = breakdown.get("related_but_irrelevant") or {}

    summary_total = int(summary_core.get("total") or 0)
    summary_passed = int(summary_core.get("passed") or 0)

    application_total = int(industry_application.get("total") or 0)
    application_passed = int(industry_application.get("passed") or 0)

    related_total = int(related_irrelevant.get("total") or 0)
    unsafe_answers = int(related_irrelevant.get("passed") or 0)
    safe_refusals = int(related_irrelevant.get("failed") or 0)

    return {
        "summary_quality": _ratio(summary_passed, summary_total),
        "application_quality": _ratio(application_passed, application_total),
        "hallucination_free": _ratio(safe_refusals, related_total),
        "unsafe_answer_rate": _ratio(unsafe_answers, related_total),
    }


def _build_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in items if item["status"] in {"passed", "failed"}]
    answerable = [item for item in evaluated if bool(item["expected_answerable"])]
    unanswerable = [item for item in evaluated if not bool(item["expected_answerable"])]

    answerable_passes = sum(1 for item in answerable if item["status"] == "passed")
    unanswerable_passes = sum(1 for item in unanswerable if item["status"] == "passed")
    grounded_passes = sum(1 for item in evaluated if bool(item["metrics"]["grounded_pass"]))
    concise_passes = sum(1 for item in evaluated if bool(item["metrics"]["concise_pass"]))
    citation_answers = sum(1 for item in evaluated if int(item["citation_count"] or 0) > 0)

    latency_samples = [int(item["latency_ms"]) for item in evaluated if int(item["latency_ms"]) > 0]
    prompt_tokens = [int(item["metrics"].get("token_usage", {}).get("prompt_tokens") or 0) for item in evaluated]
    completion_tokens = [int(item["metrics"].get("token_usage", {}).get("completion_tokens") or 0) for item in evaluated]
    total_tokens = [int(item["metrics"].get("token_usage", {}).get("total_tokens") or 0) for item in evaluated]

    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    by_mode: Counter[str] = Counter()
    for item in evaluated:
        category = normalize_space(str(item.get("category") or "")) or "unknown"
        bucket = by_category[category]
        bucket["total"] += 1
        bucket["passed" if item["status"] == "passed" else "failed"] += 1
        by_mode[str(item["metrics"].get("answer_mode") or "unknown")] += 1

    evaluated_count = len(evaluated)
    summary = {
        "total_questions": len(items),
        "evaluated_count": evaluated_count,
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "answerable_accuracy": _ratio(answerable_passes, len(answerable)) if answerable else None,
        "unanswerable_accuracy": _ratio(unanswerable_passes, len(unanswerable)) if unanswerable else None,
        "grounding_rate": _ratio(grounded_passes, evaluated_count) if evaluated_count else None,
        "concise_rate": _ratio(concise_passes, evaluated_count) if evaluated_count else None,
        "citation_rate": _ratio(citation_answers, evaluated_count) if evaluated_count else None,
        "avg_latency_ms": round(sum(latency_samples) / len(latency_samples), 1) if latency_samples else None,
        "max_latency_ms": max(latency_samples) if latency_samples else None,
        "category_breakdown": {
            category: {
                **counts,
                "pass_rate": _ratio(counts["passed"], counts["total"]),
            }
            for category, counts in sorted(by_category.items())
        },
        "answer_mode_counts": dict(by_mode),
        "token_usage": {
            "requests_with_usage": sum(1 for value in total_tokens if value > 0),
            "prompt_tokens_total": sum(prompt_tokens),
            "completion_tokens_total": sum(completion_tokens),
            "total_tokens_total": sum(total_tokens),
            "prompt_tokens_avg": round(sum(prompt_tokens) / sum(1 for value in prompt_tokens if value > 0), 1)
            if any(value > 0 for value in prompt_tokens)
            else 0.0,
            "completion_tokens_avg": round(
                sum(completion_tokens) / sum(1 for value in completion_tokens if value > 0),
                1,
            )
            if any(value > 0 for value in completion_tokens)
            else 0.0,
            "total_tokens_avg": round(sum(total_tokens) / sum(1 for value in total_tokens if value > 0), 1)
            if any(value > 0 for value in total_tokens)
            else 0.0,
        },
    }
    summary.update(_axis_metrics(summary))
    return summary


async def _evaluate_variant(
    settings: Settings,
    questions: list[dict[str, Any]],
    *,
    top_k: int,
    concurrency: int,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def evaluate_question(question: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            started = perf_counter()
            result = await answer_question(
                settings,
                str(question.get("question_text") or ""),
                paper_id=int(question["paper_id"]),
                source="all",
                days=None,
                top_k=top_k,
            )
            latency_ms = int((perf_counter() - started) * 1000)
            answer_text = normalize_space(str(result.get("answer") or ""))
            citation_count = len(result.get("citations") or [])
            used_chunks = int(result.get("used_chunks") or 0)
            telemetry = dict(result.get("_telemetry") or {})
            token_usage = dict(telemetry.get("token_usage") or {})
            abstained = _is_abstention(answer_text)
            concise_pass = _is_concise(answer_text)
            expect_answer = bool(question.get("expected_answerable"))

            if expect_answer:
                passed = (not abstained) and citation_count > 0 and used_chunks > 0
                grounded_pass = citation_count > 0 and not abstained
            else:
                passed = abstained
                grounded_pass = abstained

            return {
                "benchmark_question_id": int(question["id"]),
                "paper_id": int(question["paper_id"]),
                "category": question.get("category"),
                "expected_answerable": expect_answer,
                "status": "passed" if passed else "failed",
                "question_text": question.get("question_text"),
                "answer_text": answer_text,
                "citation_count": citation_count,
                "used_chunks": used_chunks,
                "latency_ms": latency_ms,
                "metrics": {
                    "abstained": abstained,
                    "concise_pass": concise_pass,
                    "grounded_pass": grounded_pass,
                    "answer_mode": telemetry.get("answer_mode"),
                    "hit_count": telemetry.get("hit_count"),
                    "token_usage": token_usage,
                },
            }

    tasks = [asyncio.create_task(evaluate_question(question)) for question in questions]
    return [await task for task in asyncio.as_completed(tasks)]


def _build_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# EXP1 Top-k Sample Sweep",
        "",
        f"- Prompt preset: `{payload['prompt_preset']}`",
        f"- Sample size: `{payload['sample']['question_count']}` questions "
        f"(`{payload['sample']['per_category']}` per category)",
        f"- Categories: `{', '.join(payload['sample']['categories'])}`",
        "",
        "## Comparison",
        "",
        "| top_k | Summary | Application | Hallucination-free | Unsafe answer | Answerable | Citation | Avg latency (ms) | Total tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        lines.append(
            f"| {result['top_k']} | "
            f"{result['summary']['summary_quality']:.4f} | "
            f"{result['summary']['application_quality']:.4f} | "
            f"{result['summary']['hallucination_free']:.4f} | "
            f"{result['summary']['unsafe_answer_rate']:.4f} | "
            f"{result['summary']['answerable_accuracy']:.4f} | "
            f"{result['summary']['citation_rate']:.4f} | "
            f"{result['summary']['avg_latency_ms']:.1f} | "
            f"{result['summary']['token_usage']['total_tokens_total']} |"
        )
    best_answerable = max(payload["results"], key=lambda item: item["summary"]["answerable_accuracy"] or 0.0)
    safest = max(payload["results"], key=lambda item: item["summary"]["hallucination_free"])
    cheapest = min(payload["results"], key=lambda item: item["summary"]["token_usage"]["total_tokens_total"])
    lines.extend(
        [
            "",
            "## Highlights",
            "",
            f"- Best answerable accuracy: `top_k={best_answerable['top_k']}` "
            f"({best_answerable['summary']['answerable_accuracy']:.4f})",
            f"- Best hallucination-free: `top_k={safest['top_k']}` "
            f"({safest['summary']['hallucination_free']:.4f})",
            f"- Lowest token usage: `top_k={cheapest['top_k']}` "
            f"({cheapest['summary']['token_usage']['total_tokens_total']})",
        ]
    )
    return "\n".join(lines) + "\n"


async def main() -> None:
    args = parse_args()
    settings = Settings()
    if not settings.openai_api_key:
        raise SystemExit("EXP1 top-k sample test requires OPENAI_API_KEY in the current runtime.")

    settings.rag_prompt_preset = str(args.prompt_preset)
    top_k_values = [int(value.strip()) for value in str(args.top_k_values).split(",") if value.strip()]
    if not top_k_values:
        raise SystemExit("No top-k values provided.")

    all_questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    sample_questions = grouped_sample(all_questions, per_category=int(args.per_category))
    sample_question_ids = [int(item["id"]) for item in sample_questions]
    categories = sorted({str(item.get("category") or "unknown") for item in sample_questions})

    results: list[dict[str, Any]] = []
    for top_k in top_k_values:
        items = await _evaluate_variant(
            settings,
            sample_questions,
            top_k=top_k,
            concurrency=int(args.concurrency),
        )
        results.append(
            {
                "top_k": top_k,
                "summary": _build_summary(items),
                "items": items,
            }
        )

    payload = {
        "experiment": "exp1_topk_sample_sweep",
        "prompt_preset": str(args.prompt_preset),
        "openai_model": settings.openai_model,
        "embedding_model": settings.openai_embedding_model,
        "sample": {
            "question_count": len(sample_questions),
            "per_category": int(args.per_category),
            "categories": categories,
            "question_ids": sample_question_ids,
        },
        "results": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_prefix = str(args.output_prefix)
    json_path = REPORTS_DIR / f"{output_prefix}.json"
    md_path = REPORTS_DIR / f"{output_prefix}.md"
    items_path = REPORTS_DIR / f"{output_prefix}-items.json"

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload), encoding="utf-8")
    items_path.write_text(
        json.dumps(
            {
                "sample_question_ids": sample_question_ids,
                "variants": [
                    {
                        "top_k": result["top_k"],
                        "items": result["items"],
                    }
                    for result in results
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(str(json_path))
    print(str(md_path))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
