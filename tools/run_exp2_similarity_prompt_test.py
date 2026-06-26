from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections import Counter, defaultdict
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
from app.services.rag import fallback_rag_answer, llm_rag_answer
from app.services.rag_benchmark import _is_abstention
from app.services.repository import (
    list_benchmark_questions,
    list_chunk_embeddings_for_search,
    list_rag_benchmark_run_items,
)
from app.services.vector_search import cosine_similarity, embed_texts

THRESHOLD = 0.33
TOP_K = 8
POLICY_NAME = "exp2_similarity_033_evidence_prompt_v1"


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


def _sentence_split(text: str) -> list[str]:
    cleaned = text.replace("\r", " ").replace("\n", " ")
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", cleaned) if normalize_space(segment)]


def _anchor_hits(hits: list[dict[str, Any]], anchors: list[str]) -> tuple[int, list[str]]:
    found: list[str] = []
    joined = " ".join(
        normalize_space(" ".join([str(hit.get("title") or ""), str(hit.get("summary") or ""), str(hit.get("chunk_text") or "")]))
        for hit in hits[:2]
    ).lower()
    for anchor in anchors:
        if anchor in joined:
            found.append(anchor)
    return len(found), found


def _find_citable_sentence(hits: list[dict[str, Any]], anchors: list[str]) -> str:
    for hit in hits[:2]:
        for sentence in _sentence_split(str(hit.get("chunk_text") or "")):
            lowered = sentence.lower()
            if anchors and any(anchor in lowered for anchor in anchors):
                return normalize_space(sentence)
    return ""


def _fallback_citable_sentence(hits: list[dict[str, Any]]) -> str:
    for hit in hits[:2]:
        sentences = _sentence_split(str(hit.get("chunk_text") or ""))
        if sentences:
            return normalize_space(sentences[0])
    return ""


def _score_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    passed = sum(1 for item in items if item["passed"])
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    reasons: dict[str, Counter[str]] = defaultdict(Counter)
    latency_samples = [int(item["latency_ms"]) for item in items if int(item["latency_ms"]) > 0]
    for item in items:
        bucket = by_category[item["category"]]
        bucket["total"] += 1
        bucket["passed" if item["passed"] else "failed"] += 1
        if not item["passed"] and item["block_reason"]:
            reasons[item["category"]][item["block_reason"]] += 1
    return {
        "total_questions": total,
        "passed": passed,
        "failed": total - passed,
        "answerable_accuracy": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latency_samples) / len(latency_samples), 1) if latency_samples else 0.0,
        "category_breakdown": {
            category: {
                **counts,
                "pass_rate": round(counts["passed"] / counts["total"], 4) if counts["total"] else 0.0,
            }
            for category, counts in sorted(by_category.items())
        },
        "block_reasons": {category: dict(counter) for category, counter in sorted(reasons.items())},
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    lines: list[str] = []
    lines.append("# EXP2 Similarity + Evidence + Prompt Test")
    lines.append("")
    lines.append(f"- Policy: `{payload['policy_name']}`")
    lines.append(f"- Similarity threshold: `{payload['threshold']}`")
    lines.append(f"- top_k: `{payload['top_k']}`")
    lines.append(f"- Generator mode: `{payload['generator_mode']}`")
    lines.append("")
    lines.append("## Gating policy")
    lines.append("")
    lines.append("1. `top1 similarity >= 0.33`")
    lines.append("2. Evidence inclusion:")
    lines.append("   - if anchors exist: at least one anchor must appear in the top-2 evidence window,")
    lines.append("     or `top1 >= 0.55` as a semantic override")
    lines.append("   - if no anchors exist: `top1 >= 0.42` and `top3_mean >= 0.38`")
    lines.append("3. Citation possibility:")
    lines.append("   - anchored sentence exists in top-2 chunks,")
    lines.append("   - or fallback to the first sentence of the top hit when support is strong enough")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Metric | Baseline | EXP2 | Delta |")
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
    lines.append("")
    lines.append("## Category breakdown")
    lines.append("")
    lines.append("| Category | Baseline pass | EXP2 pass | Delta |")
    lines.append("|---|---:|---:|---:|")
    for category in sorted(experiment["category_breakdown"]):
        base = baseline["category_breakdown"][category]
        exp = experiment["category_breakdown"][category]
        lines.append(
            f"| {category} | {base['passed']}/{base['total']} ({base['pass_rate']:.4f}) | "
            f"{exp['passed']}/{exp['total']} ({exp['pass_rate']:.4f}) | {exp['passed'] - base['passed']:+d} |"
        )
    lines.append("")
    lines.append("## Rescue / regression")
    lines.append("")
    lines.append(f"- Rescued from baseline failures: {payload['rescued_count']}")
    lines.append(f"- Regressed from baseline passes: {payload['regressed_count']}")
    lines.append("")
    lines.append("## Block reasons")
    lines.append("")
    for category, reasons in experiment["block_reasons"].items():
        lines.append(f"- `{category}`: {json.dumps(reasons, ensure_ascii=False)}")
    lines.append("")
    lines.append("## Sample rescued")
    lines.append("")
    for item in payload["samples"]["rescued"][:8]:
        lines.append(
            f"- [{item['category']}] {item['question']} "
            f"(top1={item['top1_similarity']:.4f}, top3={item['top3_mean_similarity']:.4f})"
        )
    lines.append("")
    lines.append("## Sample regressed")
    lines.append("")
    for item in payload["samples"]["regressed"][:8]:
        lines.append(
            f"- [{item['category']}] {item['question']} "
            f"(top1={item['top1_similarity']:.4f}, top3={item['top3_mean_similarity']:.4f}, reason={item['block_reason']})"
        )
    return "\n".join(lines)


async def _generate_answer(settings: Settings, question: str, hits: list[dict[str, Any]]) -> str:
    if settings.openai_api_key:
        result = await llm_rag_answer(settings, question, hits)
        return normalize_space(str(result.get("answer") or ""))
    return normalize_space(fallback_rag_answer(settings, question, hits))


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

    items: list[dict[str, Any]] = []
    rescued: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []

    for item, query_vector in zip(cleaned_questions, query_vectors):
        started = asyncio.get_event_loop().time()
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
            scored_hits.append({**record, "semantic_score": round(score, 4)})
        scored_hits.sort(key=lambda hit: hit["semantic_score"], reverse=True)
        hits = scored_hits[:TOP_K]

        top1 = float(hits[0]["semantic_score"]) if hits else 0.0
        top3_mean = mean(float(hit["semantic_score"]) for hit in hits[: min(3, len(hits))]) if hits else 0.0
        anchor_hit_count, found_anchors = _anchor_hits(hits, anchors)

        if anchors:
            evidence_included = anchor_hit_count >= 1 or top1 >= 0.55
        else:
            evidence_included = top1 >= 0.42 and top3_mean >= 0.38

        citation_sentence = _find_citable_sentence(hits, anchors)
        citation_possible = bool(citation_sentence)
        if not citation_possible and evidence_included:
            if anchors and top1 >= 0.55 and top3_mean >= 0.45:
                citation_sentence = _fallback_citable_sentence(hits)
                citation_possible = bool(citation_sentence)
            elif not anchors and top1 >= 0.42 and top3_mean >= 0.38:
                citation_sentence = _fallback_citable_sentence(hits)
                citation_possible = bool(citation_sentence)

        allowed = bool(hits) and top1 >= THRESHOLD and evidence_included and citation_possible
        answer_text = ""
        citation_count = 0
        used_chunks = 0
        if allowed:
            answer_text = await _generate_answer(settings, question_text, hits)
            citation_count = min(2, len(hits))
            used_chunks = len(hits)

        abstained = _is_abstention(answer_text)
        passed = allowed and (not abstained) and citation_count > 0 and used_chunks > 0
        block_reason = ""
        if not passed:
            if top1 < THRESHOLD:
                block_reason = "low_similarity"
            elif not evidence_included:
                block_reason = "missing_evidence"
            elif not citation_possible:
                block_reason = "missing_citation"
            elif abstained:
                block_reason = "generator_abstained"
            else:
                block_reason = "unknown"

        latency_ms = int((asyncio.get_event_loop().time() - started) * 1000)
        row = {
            "benchmark_question_id": int(item["id"]),
            "paper_id": paper_id,
            "category": category,
            "question": question_text,
            "top1_similarity": round(top1, 4),
            "top3_mean_similarity": round(top3_mean, 4),
            "anchor_count": len(anchors),
            "anchor_hit_count": anchor_hit_count,
            "found_anchors": found_anchors,
            "evidence_included": evidence_included,
            "citation_possible": citation_possible,
            "citation_sentence": citation_sentence,
            "allowed": allowed,
            "passed": passed,
            "answer_text": answer_text,
            "citation_count": citation_count,
            "used_chunks": used_chunks,
            "latency_ms": latency_ms,
            "block_reason": block_reason,
            "baseline_passed": baseline_pass_by_question_id.get(int(item["id"]), False),
        }
        items.append(row)
        if passed and not row["baseline_passed"]:
            rescued.append(row)
        if (not passed) and row["baseline_passed"]:
            regressed.append(row)

    experiment = _score_summary(items)
    payload = {
        "policy_name": POLICY_NAME,
        "threshold": THRESHOLD,
        "top_k": TOP_K,
        "backend_key": backend_key,
        "generator_mode": "openai_prompt" if settings.openai_api_key else "local_fallback_generation",
        "baseline": baseline_summary,
        "experiment": experiment,
        "rescued_count": len(rescued),
        "regressed_count": len(regressed),
        "samples": {
            "rescued": rescued[:20],
            "regressed": regressed[:20],
        },
        "items_path": "reports/exp2-similarity-prompt-033-items.json",
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    items_path = reports_dir / "exp2-similarity-prompt-033-items.json"
    json_path = reports_dir / "exp2-similarity-prompt-033-summary.json"
    md_path = reports_dir / "exp2-similarity-prompt-033-summary.md"
    items_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(str(json_path))
    print(str(md_path))
    print(json.dumps(
        {
            "baseline_answerable_accuracy": baseline_summary["answerable_accuracy"],
            "exp2_answerable_accuracy": experiment["answerable_accuracy"],
            "rescued_count": len(rescued),
            "regressed_count": len(regressed),
            "generator_mode": payload["generator_mode"],
        },
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    asyncio.run(main())
