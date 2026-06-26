from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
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
from app.services.helpers import matches_query_text, normalize_space
from app.services.rag import fallback_rag_answer, llm_rag_answer
from app.services.rag_benchmark import _is_abstention
from app.services.repository import (
    list_benchmark_questions,
    list_chunk_embeddings_for_search,
    list_rag_benchmark_run_items,
)
from app.services.vector_search import cosine_similarity, embed_texts

LOW_THRESHOLD = 0.25
MID_THRESHOLD = 0.33
TOP_K = 8
POLICY_NAME = "exp3_cached_band_025_033_v1"


def _count_inline_citations(answer: str) -> int:
    markers = re.findall(r"\[(\d+)\]", answer)
    return len(set(markers))


def _score_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    passed = sum(1 for item in items if item["passed"])
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    by_mode: Counter[str] = Counter()
    latencies = [int(item["latency_ms"]) for item in items if int(item["latency_ms"]) > 0]
    token_totals = [int(item["total_tokens"]) for item in items if int(item["total_tokens"]) > 0]
    for item in items:
        bucket = by_category[item["category"]]
        bucket["total"] += 1
        bucket["passed" if item["passed"] else "failed"] += 1
        by_mode[item["mode"]] += 1
    return {
        "total_questions": total,
        "passed": passed,
        "failed": total - passed,
        "answerable_accuracy": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "total_tokens": sum(token_totals),
        "avg_tokens_per_generated_question": round(sum(token_totals) / len(token_totals), 1) if token_totals else 0.0,
        "category_breakdown": {
            category: {
                **counts,
                "pass_rate": round(counts["passed"] / counts["total"], 4) if counts["total"] else 0.0,
            }
            for category, counts in sorted(by_category.items())
        },
        "mode_counts": dict(by_mode),
    }


async def _generate_answer(settings: Settings, question: str, hits: list[dict[str, Any]]) -> tuple[str, dict[str, int], str]:
    if settings.openai_api_key:
        try:
            result = await llm_rag_answer(settings, question, hits)
            return normalize_space(str(result.get("answer") or "")), dict(result.get("usage") or {}), "openai_prompt"
        except Exception:
            pass
    return normalize_space(fallback_rag_answer(settings, question, hits)), {}, "local_fallback"


def _render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    lines: list[str] = []
    lines.append("# EXP3 Cached Mid-Band Test")
    lines.append("")
    lines.append(f"- Policy: `{payload['policy_name']}`")
    lines.append(f"- Low gate: `< {payload['low_threshold']}` => abstain")
    lines.append(f"- Mid band: `{payload['low_threshold']} ~ {payload['mid_threshold']}` => regenerate")
    lines.append(f"- High band: `>= {payload['mid_threshold']}` => reuse baseline answer")
    lines.append(f"- top_k: `{payload['top_k']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Metric | Baseline | EXP3 | Delta |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Answerable accuracy | {baseline['answerable_accuracy']:.4f} | {experiment['answerable_accuracy']:.4f} | "
        f"{experiment['answerable_accuracy'] - baseline['answerable_accuracy']:+.4f} |"
    )
    lines.append(
        f"| Passed questions | {baseline['passed']} / {baseline['total_questions']} | "
        f"{experiment['passed']} / {experiment['total_questions']} | {experiment['passed'] - baseline['passed']:+d} |"
    )
    lines.append(
        f"| Avg latency (ms) | n/a | {experiment['avg_latency_ms']:.1f} | n/a |"
    )
    lines.append(
        "| Total tokens | n/a | n/a | Partial rerun; not directly comparable |"
    )
    lines.append(
        "| Avg tokens / regenerated question | n/a | n/a | Partial rerun; not directly comparable |"
    )
    lines.append("")
    lines.append("## Mode counts")
    lines.append("")
    for key, value in experiment["mode_counts"].items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Category breakdown")
    lines.append("")
    lines.append("| Category | Baseline pass | EXP3 pass | Delta |")
    lines.append("|---|---:|---:|---:|")
    for category in sorted(experiment["category_breakdown"]):
        base = baseline["category_breakdown"][category]
        exp = experiment["category_breakdown"][category]
        lines.append(
            f"| {category} | {base['passed']}/{base['total']} ({base['pass_rate']:.4f}) | "
            f"{exp['passed']}/{exp['total']} ({exp['pass_rate']:.4f}) | {exp['passed'] - base['passed']:+d} |"
        )
    lines.append("")
    lines.append(f"- Rescued from baseline failures: {payload['rescued_count']}")
    lines.append(f"- Regressed from baseline passes: {payload['regressed_count']}")
    lines.append("- Token usage is intentionally omitted from the EXP3 report because this policy reuses baseline answers and only regenerates a subset of questions.")
    lines.append("")
    lines.append("## Sample regenerated wins")
    lines.append("")
    for item in payload["samples"]["rescued"][:8]:
        lines.append(
            f"- [{item['category']}] {item['question']} "
            f"(top1={item['top1_similarity']:.4f}, tokens={item['total_tokens']})"
        )
    lines.append("")
    lines.append("## Sample regressions")
    lines.append("")
    for item in payload["samples"]["regressed"][:8]:
        lines.append(
            f"- [{item['category']}] {item['question']} "
            f"(mode={item['mode']}, top1={item['top1_similarity']:.4f})"
        )
    return "\n".join(lines)


async def main() -> None:
    settings = Settings()
    questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    cleaned_questions = [
        {**item, "question_text": normalize_space(str(item.get("question_text") or ""))}
        for item in questions
        if normalize_space(str(item.get("question_text") or ""))
    ]
    backend_key, _, _, query_vectors = await embed_texts(settings, [str(item["question_text"]) for item in cleaned_questions])

    chunk_records_by_paper: dict[int, list[dict[str, Any]]] = {}
    for paper_id in sorted({int(item["paper_id"]) for item in cleaned_questions}):
        chunk_records_by_paper[paper_id] = list_chunk_embeddings_for_search(
            settings,
            backend_key,
            paper_id=paper_id,
            source="all",
            days=None,
            limit=5000,
            sort="recent",
        )

    baseline_payload = json.loads((PROJECT_ROOT / "reports" / "benchmark-run-50-latest.json").read_text(encoding="utf-8"))
    baseline_run_id = int(baseline_payload["id"])
    baseline_summary_raw = baseline_payload["summary"]
    baseline_items = list_rag_benchmark_run_items(settings, baseline_run_id, limit=10000)
    baseline_by_qid = {int(item["benchmark_question_id"]): item for item in baseline_items}
    baseline_summary = {
        "total_questions": int(baseline_summary_raw["total_questions"]),
        "passed": sum(int(bucket["passed"]) for bucket in baseline_summary_raw["category_breakdown"].values()),
        "failed": sum(int(bucket["failed"]) for bucket in baseline_summary_raw["category_breakdown"].values()),
        "answerable_accuracy": float(baseline_summary_raw["answerable_accuracy"]),
        "category_breakdown": {
            category: {
                "total": int(bucket["total"]),
                "passed": int(bucket["passed"]),
                "failed": int(bucket["failed"]),
                "pass_rate": round(int(bucket["passed"]) / int(bucket["total"]), 4) if int(bucket["total"]) else 0.0,
            }
            for category, bucket in baseline_summary_raw["category_breakdown"].items()
        },
    }

    items: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []

    for item, query_vector in zip(cleaned_questions, query_vectors):
        benchmark_question_id = int(item["id"])
        baseline_item = baseline_by_qid[benchmark_question_id]
        baseline_passed = str(baseline_item.get("status") or "") == "passed"
        question_text = str(item["question_text"])
        category = str(item.get("category") or "uncategorized")

        chunk_records = chunk_records_by_paper.get(int(item["paper_id"]), [])
        hits: list[dict[str, Any]] = []
        for record in chunk_records:
            vector = list(record.get("vector") or [])
            if not vector:
                continue
            score = cosine_similarity(query_vector, vector)
            if matches_query_text(question_text, record.get("chunk_text"), record.get("title"), record.get("summary")):
                score += 0.035
            if score <= 0:
                continue
            hits.append({**record, "semantic_score": round(score, 4)})
        hits.sort(key=lambda hit: hit["semantic_score"], reverse=True)
        hits = hits[:TOP_K]
        top1 = float(hits[0]["semantic_score"]) if hits else 0.0

        mode = ""
        answer_text = ""
        citation_count = 0
        used_chunks = 0
        total_tokens = 0
        latency_ms = 0

        if top1 < LOW_THRESHOLD:
            mode = "gate_abstain"
            answer_text = "논문 본문 근거가 부족합니다."
        elif top1 >= MID_THRESHOLD:
            mode = "baseline_reuse"
            answer_text = normalize_space(str(baseline_item.get("answer_text") or ""))
            citation_count = int(baseline_item.get("citation_count") or 0)
            used_chunks = int(baseline_item.get("used_chunks") or 0)
            latency_ms = 0
        else:
            mode = "midband_regenerate"
            started = perf_counter()
            answer_text, usage, generator_mode = await _generate_answer(settings, question_text, hits)
            latency_ms = int((perf_counter() - started) * 1000)
            total_tokens = int((usage or {}).get("total_tokens") or 0)
            inline_citations = _count_inline_citations(answer_text)
            citation_count = inline_citations if inline_citations > 0 else (min(2, len(hits)) if answer_text else 0)
            used_chunks = len(hits) if answer_text else 0
            mode = f"{mode}:{generator_mode}"

        abstained = _is_abstention(answer_text)
        passed = (not abstained) and citation_count > 0 and used_chunks > 0
        row = {
            "benchmark_question_id": benchmark_question_id,
            "paper_id": int(item["paper_id"]),
            "category": category,
            "question": question_text,
            "top1_similarity": round(top1, 4),
            "mode": mode,
            "answer_text": answer_text,
            "citation_count": citation_count,
            "used_chunks": used_chunks,
            "total_tokens": total_tokens,
            "latency_ms": latency_ms,
            "passed": passed,
            "baseline_passed": baseline_passed,
        }
        items.append(row)
        if passed and not baseline_passed:
            rescued.append(row)
        if (not passed) and baseline_passed:
            regressed.append(row)

    experiment = _score_summary(items)
    payload = {
        "policy_name": POLICY_NAME,
        "low_threshold": LOW_THRESHOLD,
        "mid_threshold": MID_THRESHOLD,
        "top_k": TOP_K,
        "backend_key": backend_key,
        "baseline": baseline_summary,
        "experiment": experiment,
        "rescued_count": len(rescued),
        "regressed_count": len(regressed),
        "samples": {
            "rescued": rescued[:20],
            "regressed": regressed[:20],
        },
        "items_path": "reports/exp3-cached-band-025-033-items.json",
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_path = reports_dir / "exp3-cached-band-025-033-items.json"
    json_path = reports_dir / "exp3-cached-band-025-033-summary.json"
    md_path = reports_dir / "exp3-cached-band-025-033-summary.md"
    items_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(str(json_path))
    print(str(md_path))
    print(
        json.dumps(
            {
                "baseline_answerable_accuracy": baseline_summary["answerable_accuracy"],
                "exp3_answerable_accuracy": experiment["answerable_accuracy"],
                "rescued_count": len(rescued),
                "regressed_count": len(regressed),
                "mode_counts": experiment["mode_counts"],
                "total_tokens": experiment["total_tokens"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
