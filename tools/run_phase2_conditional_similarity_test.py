from __future__ import annotations

import asyncio
import json
import os
import re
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
from app.services.repository import (
    list_benchmark_questions,
    list_chunk_embeddings_for_search,
    list_rag_benchmark_run_items,
)
from app.services.vector_search import cosine_similarity, embed_texts

THRESHOLD = 0.33
TOP_K = 8
POLICY_NAME = "phase2_conditional_similarity_033_v1"


def _sentence_split(text: str) -> list[str]:
    cleaned = text.replace("\r", " ").replace("\n", " ")
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", cleaned) if normalize_space(segment)]


def _extract_anchor_terms(question: str) -> list[str]:
    raw_terms = re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}|[0-9]+(?:\.[0-9]+)?", question)
    anchors: list[str] = []
    seen: set[str] = set()
    for term in raw_terms:
        normalized = term.strip().lower()
        if len(normalized) < 2:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        anchors.append(normalized)
    return anchors


def _chunk_contains_anchors(text: str, anchors: list[str]) -> bool:
    haystack = text.lower()
    return any(anchor in haystack for anchor in anchors)


def _find_citable_sentence(hits: list[dict[str, Any]], anchors: list[str]) -> str:
    for hit in hits[:2]:
        for sentence in _sentence_split(str(hit.get("chunk_text") or "")):
            lowered = sentence.lower()
            if anchors:
                if any(anchor in lowered for anchor in anchors):
                    return normalize_space(sentence)
    return ""


def _fallback_citable_sentence(hits: list[dict[str, Any]]) -> str:
    for hit in hits[:2]:
        sentences = _sentence_split(str(hit.get("chunk_text") or ""))
        if sentences:
            return normalize_space(sentences[0])
    return ""


def _summarize_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    passed = sum(1 for item in items if item["passed"])
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    for item in items:
        bucket = by_category[item["category"]]
        bucket["total"] += 1
        bucket["passed" if item["passed"] else "failed"] += 1
    return {
        "total_questions": total,
        "passed": passed,
        "failed": total - passed,
        "answerable_accuracy": round(passed / total, 4) if total else 0.0,
        "category_breakdown": {
            category: {
                **counts,
                "pass_rate": round(counts["passed"] / counts["total"], 4) if counts["total"] else 0.0,
            }
            for category, counts in sorted(by_category.items())
        },
    }


def _markdown_report(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    lines: list[str] = []
    lines.append("# Phase 2 Conditional Similarity Test")
    lines.append("")
    lines.append(f"- Policy: `{payload['policy_name']}`")
    lines.append(f"- Threshold: `{payload['threshold']}`")
    lines.append(f"- top_k: `{payload['top_k']}`")
    lines.append("")
    lines.append("## Rule")
    lines.append("")
    lines.append("Allow an answer when all of the following are true:")
    lines.append(f"1. `top1 similarity >= {payload['threshold']}`")
    lines.append("2. Evidence inclusion: either")
    lines.append("   - the top hits contain at least one English/alphanumeric anchor from the question, or")
    lines.append("   - there are no such anchors and the semantic support is strong enough (`top1 >= 0.45` and `top3_mean >= 0.40`)")
    lines.append("3. Citation possibility: either")
    lines.append("   - a sentence in the top-2 hits contains one of the question anchors, or")
    lines.append("   - there are no anchors and a fallback sentence can be quoted from a strong top hit")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Metric | Baseline | Phase 2 | Delta |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Answerable accuracy | {baseline['answerable_accuracy']:.4f} | {experiment['answerable_accuracy']:.4f} | "
        f"{experiment['answerable_accuracy'] - baseline['answerable_accuracy']:+.4f} |"
    )
    lines.append(
        f"| Passed questions | {baseline['passed']} / {baseline['total_questions']} | "
        f"{experiment['passed']} / {experiment['total_questions']} | {experiment['passed'] - baseline['passed']:+d} |"
    )
    lines.append("")
    lines.append("## Category breakdown")
    lines.append("")
    lines.append("| Category | Baseline pass | Phase 2 pass | Delta |")
    lines.append("|---|---:|---:|---:|")
    for category in sorted(experiment["category_breakdown"]):
        base_bucket = baseline["category_breakdown"][category]
        exp_bucket = experiment["category_breakdown"][category]
        lines.append(
            f"| {category} | {base_bucket['passed']}/{base_bucket['total']} ({base_bucket['pass_rate']:.4f}) | "
            f"{exp_bucket['passed']}/{exp_bucket['total']} ({exp_bucket['pass_rate']:.4f}) | "
            f"{exp_bucket['passed'] - base_bucket['passed']:+d} |"
        )
    lines.append("")
    lines.append("## Rescue summary")
    lines.append("")
    lines.append(f"- Newly rescued from baseline failures: {payload['rescued_count']}")
    lines.append(f"- Baseline passes that became blocked: {payload['regressed_count']}")
    lines.append("")
    lines.append("## Sample rescued questions")
    lines.append("")
    for item in payload["samples"]["rescued"][:8]:
        lines.append(f"- [{item['category']}] {item['question']} (top1={item['top1_similarity']:.4f}, top3={item['top3_mean_similarity']:.4f})")
    lines.append("")
    lines.append("## Sample still-blocked questions")
    lines.append("")
    for item in payload["samples"]["still_blocked"][:8]:
        lines.append(
            f"- [{item['category']}] {item['question']} "
            f"(top1={item['top1_similarity']:.4f}, top3={item['top3_mean_similarity']:.4f}, reason={item['block_reason']})"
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

    backend_key, _, _, query_vectors = await embed_texts(
        settings,
        [str(item["question_text"]) for item in cleaned_questions],
    )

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

    baseline_path = PROJECT_ROOT / "reports" / "benchmark-run-50-latest.json"
    baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_run_id = int(baseline_payload["id"])
    baseline_summary_raw = baseline_payload["summary"]
    baseline_items = list_rag_benchmark_run_items(settings, baseline_run_id, limit=10000)
    baseline_pass_by_question_id = {
        int(item["benchmark_question_id"]): str(item.get("status") or "") == "passed"
        for item in baseline_items
    }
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

    experiment_items: list[dict[str, Any]] = []
    rescued_items: list[dict[str, Any]] = []
    blocked_items: list[dict[str, Any]] = []

    for item, query_vector in zip(cleaned_questions, query_vectors):
        paper_id = int(item["paper_id"])
        category = str(item.get("category") or "uncategorized")
        question_text = str(item["question_text"])
        anchors = _extract_anchor_terms(question_text)
        chunk_records = chunk_records_by_paper.get(paper_id, [])

        scored_hits: list[dict[str, Any]] = []
        for record in chunk_records:
            vector = list(record.get("vector") or [])
            if not vector:
                continue
            score = cosine_similarity(query_vector, vector)
            scored_hits.append(
                {
                    **record,
                    "semantic_score": round(score, 4),
                }
            )
        scored_hits.sort(key=lambda hit: hit["semantic_score"], reverse=True)
        hits = scored_hits[:TOP_K]
        top1 = float(hits[0]["semantic_score"]) if hits else 0.0
        top3_mean = mean(float(hit["semantic_score"]) for hit in hits[: min(3, len(hits))]) if hits else 0.0

        top_text_blob = " ".join(
            normalize_space(" ".join([str(hit.get("title") or ""), str(hit.get("summary") or ""), str(hit.get("chunk_text") or "")]))
            for hit in hits[:2]
        ).lower()
        evidence_included = False
        citation_possible = False
        citation_sentence = ""
        if anchors:
            evidence_included = _chunk_contains_anchors(top_text_blob, anchors)
            citation_sentence = _find_citable_sentence(hits, anchors)
            citation_possible = bool(citation_sentence)
        else:
            evidence_included = top1 >= 0.45 and top3_mean >= 0.40
            citation_sentence = _fallback_citable_sentence(hits)
            citation_possible = bool(citation_sentence) and evidence_included

        allowed = bool(hits) and top1 >= THRESHOLD and evidence_included and citation_possible

        baseline_passed = baseline_pass_by_question_id.get(int(item["id"]), False)

        row = {
            "paper_id": paper_id,
            "category": category,
            "question": question_text,
            "top1_similarity": round(top1, 4),
            "top3_mean_similarity": round(top3_mean, 4),
            "anchor_count": len(anchors),
            "evidence_included": evidence_included,
            "citation_possible": citation_possible,
            "passed": allowed,
            "baseline_passed": baseline_passed,
            "block_reason": "" if allowed else (
                "low_similarity" if top1 < THRESHOLD else
                "missing_evidence" if not evidence_included else
                "missing_citation"
            ),
            "citation_sentence": citation_sentence,
        }
        experiment_items.append(row)
        if allowed and not baseline_passed:
            rescued_items.append(row)
        if (not allowed) and baseline_passed:
            blocked_items.append(row)

    experiment_summary = _summarize_items(experiment_items)
    payload = {
        "policy_name": POLICY_NAME,
        "threshold": THRESHOLD,
        "top_k": TOP_K,
        "backend_key": backend_key,
        "baseline": baseline_summary,
        "experiment": experiment_summary,
        "rescued_count": len(rescued_items),
        "regressed_count": len(blocked_items),
        "samples": {
            "rescued": rescued_items[:20],
            "still_blocked": [item for item in experiment_items if not item["passed"]][:20],
        },
        "items_path": "reports/phase2-conditional-similarity-033-items.json",
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_path = reports_dir / "phase2-conditional-similarity-033-items.json"
    json_path = reports_dir / "phase2-conditional-similarity-033-summary.json"
    md_path = reports_dir / "phase2-conditional-similarity-033-summary.md"
    items_path.write_text(json.dumps(experiment_items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    print(str(json_path))
    print(str(md_path))
    print(json.dumps({
        "baseline_answerable_accuracy": baseline_summary["answerable_accuracy"],
        "phase2_answerable_accuracy": experiment_summary["answerable_accuracy"],
        "rescued_count": len(rescued_items),
        "regressed_count": len(blocked_items),
    }, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
