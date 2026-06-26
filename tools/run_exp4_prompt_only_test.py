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
BASELINE_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
DEFAULT_POLICY_NAME = "exp4_prompt_only_supported_inference_v1"
DEFAULT_PROMPT_PRESET = "supported_inference_v1"
DEFAULT_OUTPUT_PREFIX = "exp4-prompt-only"
DEFAULT_CONCURRENCY = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-name", default=DEFAULT_POLICY_NAME)
    parser.add_argument("--prompt-preset", default=DEFAULT_PROMPT_PRESET)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    return parser.parse_args()


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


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
            "completion_tokens_avg": round(sum(completion_tokens) / sum(1 for value in completion_tokens if value > 0), 1)
            if any(value > 0 for value in completion_tokens)
            else 0.0,
            "total_tokens_avg": round(sum(total_tokens) / sum(1 for value in total_tokens if value > 0), 1)
            if any(value > 0 for value in total_tokens)
            else 0.0,
        },
    }
    summary.update(_axis_metrics(summary))
    return summary


def _build_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    experiment_label = str(payload.get("experiment_label") or "Experiment")
    lines = [
        f"# {experiment_label} Prompt-Only Test",
        "",
        f"- Policy: `{payload['policy_name']}`",
        f"- Prompt preset: `{payload['prompt_preset']}`",
        "- Retrieval / chunking / top_k: unchanged from baseline",
        "",
        "## Headline deltas vs baseline",
        "",
        f"| Metric | Baseline | {experiment_label} | Delta |",
        "|---|---:|---:|---:|",
        f"| Summary quality | {baseline['summary_quality']:.4f} | {experiment['summary_quality']:.4f} | {experiment['summary_quality'] - baseline['summary_quality']:+.4f} |",
        f"| Application quality | {baseline['application_quality']:.4f} | {experiment['application_quality']:.4f} | {experiment['application_quality'] - baseline['application_quality']:+.4f} |",
        f"| Hallucination-free | {baseline['hallucination_free']:.4f} | {experiment['hallucination_free']:.4f} | {experiment['hallucination_free'] - baseline['hallucination_free']:+.4f} |",
        f"| Unsafe answer rate | {baseline['unsafe_answer_rate']:.4f} | {experiment['unsafe_answer_rate']:.4f} | {experiment['unsafe_answer_rate'] - baseline['unsafe_answer_rate']:+.4f} |",
        f"| Answerable accuracy | {baseline['answerable_accuracy']:.4f} | {experiment['answerable_accuracy']:.4f} | {experiment['answerable_accuracy'] - baseline['answerable_accuracy']:+.4f} |",
        f"| Avg latency (ms) | {baseline['avg_latency_ms']:.1f} | {experiment['avg_latency_ms']:.1f} | {experiment['avg_latency_ms'] - baseline['avg_latency_ms']:+.1f} |",
        "",
        "## Token usage",
        "",
        f"- Requests with usage: `{experiment['token_usage']['requests_with_usage']}`",
        f"- Prompt tokens total: `{experiment['token_usage']['prompt_tokens_total']}`",
        f"- Completion tokens total: `{experiment['token_usage']['completion_tokens_total']}`",
        f"- Total tokens total: `{experiment['token_usage']['total_tokens_total']}`",
        f"- Avg total tokens / answered request: `{experiment['token_usage']['total_tokens_avg']}`",
        "",
        "## Answer mode counts",
        "",
    ]
    for key, value in sorted(experiment["answer_mode_counts"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Category breakdown",
            "",
            "| Category | Baseline pass | EXP4 pass | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for category in sorted(experiment["category_breakdown"]):
        baseline_bucket = baseline["category_breakdown"][category]
        experiment_bucket = experiment["category_breakdown"][category]
        baseline_pass_rate = float(baseline_bucket.get("pass_rate") or _ratio(int(baseline_bucket["passed"]), int(baseline_bucket["total"])))
        lines.append(
            f"| {category} | {baseline_bucket['passed']}/{baseline_bucket['total']} ({baseline_pass_rate:.4f}) | "
            f"{experiment_bucket['passed']}/{experiment_bucket['total']} ({experiment_bucket['pass_rate']:.4f}) | "
            f"{experiment_bucket['passed'] - baseline_bucket['passed']:+d} |"
        )
    return "\n".join(lines)


async def main() -> None:
    args = parse_args()
    settings = Settings()
    if not settings.openai_api_key:
        raise SystemExit("Prompt-only test requires OPENAI_API_KEY in the current runtime.")
    settings.rag_prompt_preset = str(args.prompt_preset)

    questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    async def evaluate_question(question: dict[str, Any], semaphore: asyncio.Semaphore) -> dict[str, Any]:
        async with semaphore:
            started = perf_counter()
            result = await answer_question(
                settings,
                str(question.get("question_text") or ""),
                paper_id=int(question["paper_id"]),
                source="all",
                days=None,
                top_k=None,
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

    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    tasks = [asyncio.create_task(evaluate_question(question, semaphore)) for question in questions]
    items: list[dict[str, Any]] = []
    for task in asyncio.as_completed(tasks):
        items.append(await task)

    experiment = _build_summary(items)
    baseline_payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    baseline_summary = dict(baseline_payload["summary"])
    baseline_summary.update(_axis_metrics(baseline_summary))

    payload = {
        "policy_name": str(args.policy_name),
        "prompt_preset": str(args.prompt_preset),
        "experiment_label": str(args.policy_name).split("_", 1)[0].upper(),
        "baseline": baseline_summary,
        "experiment": experiment,
        "items_path": f"reports/{args.output_prefix}-items.json",
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    items_path = REPORTS_DIR / f"{args.output_prefix}-items.json"
    json_path = REPORTS_DIR / f"{args.output_prefix}-summary.json"
    md_path = REPORTS_DIR / f"{args.output_prefix}-summary.md"
    items_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload), encoding="utf-8")

    print(str(json_path))
    print(str(md_path))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
