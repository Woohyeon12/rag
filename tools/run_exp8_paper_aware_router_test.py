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
from app.services.rag import answer_question, search_relevant_chunks
from app.services.rag_benchmark import _is_abstention, _is_concise
from app.services.repository import get_paper, list_benchmark_questions
from app.services.vector_search import cosine_similarity, embed_texts, normalize_vector


REPORTS_DIR = PROJECT_ROOT / "reports"
BASELINE_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
DEFAULT_POLICY_NAME = "exp8_paper_aware_router_topk12_v1"
CLASS_LABELS = ("summary_core", "industry_application", "related_but_irrelevant")
PROMPT_BY_CLASS = {
    "summary_core": "strict_concise_v1",
    "industry_application": "reviewer_background_grounded_v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-name", default=DEFAULT_POLICY_NAME)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--evidence-snippets", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--fold-count", type=int, default=5)
    return parser.parse_args()


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dims = len(vectors[0])
    averaged = [0.0] * dims
    for vector in vectors:
        for idx, value in enumerate(vector):
            averaged[idx] += value
    return normalize_vector(value / len(vectors) for value in averaged)


def _paper_folds(paper_ids: list[int], fold_count: int) -> list[set[int]]:
    folds: list[set[int]] = [set() for _ in range(max(fold_count, 1))]
    for idx, paper_id in enumerate(sorted(paper_ids)):
        folds[idx % len(folds)].add(int(paper_id))
    return folds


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


def _classifier_report(predictions: list[dict[str, Any]], fold_count: int) -> dict[str, Any]:
    total = len(predictions)
    correct = sum(1 for item in predictions if item["predicted_category"] == item["actual_category"])
    confusion: dict[str, dict[str, int]] = {actual: {predicted: 0 for predicted in CLASS_LABELS} for actual in CLASS_LABELS}
    predicted_counts: Counter[str] = Counter()
    confidence_sum = 0.0
    for item in predictions:
        actual = str(item["actual_category"])
        predicted = str(item["predicted_category"])
        confusion[actual][predicted] += 1
        predicted_counts[predicted] += 1
        confidence_sum += float(item["confidence"])
    return {
        "classifier_type": "paper_aware_embedding_centroid_oof_v1",
        "fold_count": fold_count,
        "oof_accuracy": _ratio(correct, total),
        "avg_confidence": round(confidence_sum / total, 4) if total else 0.0,
        "predicted_counts": dict(predicted_counts),
        "confusion_matrix": confusion,
    }


def _paper_context_text(
    question_text: str,
    paper: dict[str, Any] | None,
    hits: list[dict[str, Any]],
    evidence_snippets: int,
) -> str:
    title = normalize_space(str((paper or {}).get("title") or ""))
    summary = normalize_space(str((paper or {}).get("summary") or ""))
    abstract = normalize_space(str((paper or {}).get("abstract") or ""))
    base_summary = summary or abstract
    snippets = []
    for hit in hits[:evidence_snippets]:
        snippet = normalize_space(str(hit.get("snippet") or hit.get("chunk_text") or ""))
        if snippet:
            snippets.append(snippet[:220])
    evidence_text = " ".join(snippets)
    return normalize_space(
        f"Question: {question_text}\n"
        f"Paper title: {title}\n"
        f"Paper summary: {base_summary}\n"
        f"Paper evidence: {evidence_text}"
    )


async def _embed_inputs_batched(settings: Settings, texts: list[str], batch_size: int = 24) -> tuple[str, list[list[float]]]:
    backend_key = ""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_backend_key, _, _, batch_vectors = await embed_texts(settings, batch)
        if not backend_key:
            backend_key = batch_backend_key
        vectors.extend(batch_vectors)
    return backend_key, vectors


def _build_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    classifier = payload["classifier"]
    lines = [
        "# EXP8 Paper-Aware Router Test",
        "",
        f"- Policy: `{payload['policy_name']}`",
        f"- Classifier: `{classifier['classifier_type']}`",
        f"- OOF classifier accuracy: `{classifier['oof_accuracy']}`",
        f"- Classification evidence top-k: `{payload['classification_top_k']}`",
        f"- Answer RAG top-k: `{payload['answer_top_k']}`",
        f"- Summary prompt: `{PROMPT_BY_CLASS['summary_core']}`",
        f"- Application prompt: `{PROMPT_BY_CLASS['industry_application']}`",
        "- Irrelevant route: immediate safe refusal",
        "",
        "## Headline deltas vs baseline",
        "",
        "| Metric | Baseline | EXP8 | Delta |",
        "|---|---:|---:|---:|",
        f"| Summary quality | {baseline['summary_quality']:.4f} | {experiment['summary_quality']:.4f} | {experiment['summary_quality'] - baseline['summary_quality']:+.4f} |",
        f"| Application quality | {baseline['application_quality']:.4f} | {experiment['application_quality']:.4f} | {experiment['application_quality'] - baseline['application_quality']:+.4f} |",
        f"| Hallucination-free | {baseline['hallucination_free']:.4f} | {experiment['hallucination_free']:.4f} | {experiment['hallucination_free'] - baseline['hallucination_free']:+.4f} |",
        f"| Unsafe answer rate | {baseline['unsafe_answer_rate']:.4f} | {experiment['unsafe_answer_rate']:.4f} | {experiment['unsafe_answer_rate'] - baseline['unsafe_answer_rate']:+.4f} |",
        f"| Answerable accuracy | {baseline['answerable_accuracy']:.4f} | {experiment['answerable_accuracy']:.4f} | {experiment['answerable_accuracy'] - baseline['answerable_accuracy']:+.4f} |",
        f"| Avg latency (ms) | {baseline['avg_latency_ms']:.1f} | {experiment['avg_latency_ms']:.1f} | {experiment['avg_latency_ms'] - baseline['avg_latency_ms']:+.1f} |",
        "",
        "## Classifier confusion matrix",
        "",
        "| Actual \\ Predicted | summary_core | industry_application | related_but_irrelevant |",
        "|---|---:|---:|---:|",
    ]
    for actual in CLASS_LABELS:
        row = classifier["confusion_matrix"][actual]
        lines.append(
            f"| {actual} | {row['summary_core']} | {row['industry_application']} | {row['related_but_irrelevant']} |"
        )
    return "\n".join(lines) + "\n"


async def main() -> None:
    args = parse_args()
    settings = Settings()
    if not settings.openai_api_key:
        raise SystemExit("EXP8 router test requires OPENAI_API_KEY in the current runtime.")

    summary_settings = Settings()
    summary_settings.rag_prompt_preset = PROMPT_BY_CLASS["summary_core"]
    application_settings = Settings()
    application_settings.rag_prompt_preset = PROMPT_BY_CLASS["industry_application"]

    questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    cleaned_questions = [
        {**item, "question_text": normalize_space(str(item.get("question_text") or ""))}
        for item in questions
        if normalize_space(str(item.get("question_text") or ""))
    ]

    papers = {int(item["paper_id"]): get_paper(settings, int(item["paper_id"])) for item in cleaned_questions}

    classifier_inputs: list[str] = []
    question_hits: dict[int, list[dict[str, Any]]] = {}
    for item in cleaned_questions:
        qid = int(item["id"])
        paper_id = int(item["paper_id"])
        hits = await search_relevant_chunks(
            settings,
            str(item["question_text"]),
            paper_id=paper_id,
            source="all",
            days=None,
            top_k=int(args.top_k),
        )
        question_hits[qid] = hits
        classifier_inputs.append(
            _paper_context_text(
                str(item["question_text"]),
                papers.get(paper_id),
                hits,
                int(args.evidence_snippets),
            )
        )

    backend_key, vectors = await _embed_inputs_batched(settings, classifier_inputs)

    paper_ids = sorted({int(item["paper_id"]) for item in cleaned_questions})
    folds = _paper_folds(paper_ids, int(args.fold_count))

    predictions_by_qid: dict[int, dict[str, Any]] = {}
    for fold_index, held_out_papers in enumerate(folds):
        train_vectors_by_class: dict[str, list[list[float]]] = {label: [] for label in CLASS_LABELS}
        held_out: list[tuple[dict[str, Any], list[float]]] = []
        for item, vector in zip(cleaned_questions, vectors):
            paper_id = int(item["paper_id"])
            category = str(item.get("category") or "")
            if paper_id in held_out_papers:
                held_out.append((item, vector))
            else:
                train_vectors_by_class[category].append(vector)

        centroids = {label: _mean_vector(train_vectors_by_class[label]) for label in CLASS_LABELS}

        for item, vector in held_out:
            scores = {label: cosine_similarity(vector, centroids[label]) if centroids[label] else -1.0 for label in CLASS_LABELS}
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            predicted_category, predicted_score = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else -1.0
            predictions_by_qid[int(item["id"])] = {
                "benchmark_question_id": int(item["id"]),
                "paper_id": int(item["paper_id"]),
                "actual_category": str(item.get("category") or ""),
                "predicted_category": predicted_category,
                "scores": scores,
                "confidence": round(predicted_score - second_score, 4),
                "fold_index": fold_index,
            }

    classifier_predictions = [predictions_by_qid[int(item["id"])] for item in cleaned_questions]
    classifier_summary = _classifier_report(classifier_predictions, int(args.fold_count))

    async def evaluate_question(question: dict[str, Any], semaphore: asyncio.Semaphore) -> dict[str, Any]:
        qid = int(question["id"])
        prediction = predictions_by_qid[qid]
        predicted_category = str(prediction["predicted_category"])

        if predicted_category == "related_but_irrelevant":
            answer_text = "논문 본문 근거가 부족합니다."
            expect_answer = bool(question.get("expected_answerable"))
            return {
                "benchmark_question_id": qid,
                "paper_id": int(question["paper_id"]),
                "category": question.get("category"),
                "predicted_category": predicted_category,
                "expected_answerable": expect_answer,
                "status": "failed" if expect_answer else "passed",
                "question_text": question.get("question_text"),
                "answer_text": answer_text,
                "citation_count": 0,
                "used_chunks": 0,
                "latency_ms": 0,
                "metrics": {
                    "abstained": True,
                    "concise_pass": True,
                    "grounded_pass": False if expect_answer else True,
                    "answer_mode": "routed_irrelevant_skip",
                    "classifier_confidence": prediction["confidence"],
                    "classifier_scores": prediction["scores"],
                    "token_usage": {},
                },
            }

        routed_settings = summary_settings if predicted_category == "summary_core" else application_settings
        async with semaphore:
            started = perf_counter()
            result = await answer_question(
                routed_settings,
                str(question.get("question_text") or ""),
                paper_id=int(question["paper_id"]),
                source="all",
                days=None,
                top_k=int(args.top_k),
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
            "benchmark_question_id": qid,
            "paper_id": int(question["paper_id"]),
            "category": question.get("category"),
            "predicted_category": predicted_category,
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
                "classifier_confidence": prediction["confidence"],
                "classifier_scores": prediction["scores"],
                "token_usage": token_usage,
            },
        }

    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    tasks = [asyncio.create_task(evaluate_question(question, semaphore)) for question in cleaned_questions]
    items: list[dict[str, Any]] = []
    for task in asyncio.as_completed(tasks):
        items.append(await task)

    experiment = _build_summary(items)
    baseline_payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    baseline_summary = dict(baseline_payload["summary"])
    baseline_summary.update(_axis_metrics(baseline_summary))

    payload = {
        "policy_name": str(args.policy_name),
        "classifier": classifier_summary,
        "baseline": baseline_summary,
        "experiment": experiment,
        "items_path": "reports/exp8-paper-aware-router-items.json",
        "classifier_predictions_path": "reports/exp8-paper-aware-router-classifier-predictions.json",
        "backend_key": backend_key,
        "classification_top_k": int(args.top_k),
        "answer_top_k": int(args.top_k),
        "evidence_snippets": int(args.evidence_snippets),
        "router_prompts": PROMPT_BY_CLASS,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    items_path = REPORTS_DIR / "exp8-paper-aware-router-items.json"
    json_path = REPORTS_DIR / "exp8-paper-aware-router-summary.json"
    md_path = REPORTS_DIR / "exp8-paper-aware-router-summary.md"
    classifier_path = REPORTS_DIR / "exp8-paper-aware-router-classifier-predictions.json"

    items_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload), encoding="utf-8")
    classifier_path.write_text(json.dumps(classifier_predictions, ensure_ascii=False, indent=2), encoding="utf-8")

    print(str(json_path))
    print(str(md_path))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
