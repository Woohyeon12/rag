from __future__ import annotations

import asyncio
import argparse
import json
import os
import re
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
from app.services.rag import (
    _insufficient_evidence_answer,
    _scope_refusal_reason,
    llm_rag_answer,
    search_relevant_chunks,
)
from app.services.rag_benchmark import _is_abstention, _is_concise
from app.services.repository import list_benchmark_questions
from app.services.vector_search import cosine_similarity, embed_texts, local_embed_text, normalize_vector


REPORTS_DIR = PROJECT_ROOT / "reports"
BASELINE_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
DEFAULT_POLICY_NAME = "exp14_mmr_contextual_compression_v1"
DEFAULT_OUTPUT_PREFIX = "exp14-mmr-contextual-compression"
CLASS_LABELS = ("summary_core", "industry_application", "related_but_irrelevant")
PROMPT_BY_CLASS = {
    "summary_core": "strict_concise_v1",
    "industry_application": "reviewer_background_grounded_v1",
}
RETRIEVE_TOP_K = 20
FINAL_TOP_K_BY_CLASS = {
    "summary_core": 4,
    "industry_application": 6,
}
SENTENCES_PER_CHUNK_BY_CLASS = {
    "summary_core": 1,
    "industry_application": 2,
}
MMR_LAMBDA = 0.72
DEFAULT_CONCURRENCY = 8
DEFAULT_FOLD_COUNT = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-name", default=DEFAULT_POLICY_NAME)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--retrieve-top-k", type=int, default=RETRIEVE_TOP_K)
    parser.add_argument("--mmr-lambda", type=float, default=MMR_LAMBDA)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--fold-count", type=int, default=DEFAULT_FOLD_COUNT)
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


def _tokenize_for_overlap(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9가-힣]{2,}", normalize_space(text).lower()))


def _split_sentences(text: str) -> list[str]:
    cleaned = normalize_space(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", cleaned)
    sentences = [normalize_space(part) for part in parts if len(normalize_space(part)) >= 18]
    if sentences:
        return sentences
    return [cleaned]


def _bounded_text(text: str, max_chars: int) -> str:
    cleaned = normalize_space(text)
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped or cleaned[:max_chars].strip()


def _mmr_select_hits(hits: list[dict[str, Any]], final_k: int, mmr_lambda: float) -> list[dict[str, Any]]:
    if len(hits) <= final_k:
        return hits

    scores = [float(hit.get("semantic_score") or 0.0) for hit in hits]
    min_score = min(scores)
    max_score = max(scores)

    def relevance(index: int) -> float:
        score = scores[index]
        if max_score > min_score:
            return (score - min_score) / (max_score - min_score)
        return score

    selected_indexes: list[int] = []
    candidate_indexes = set(range(len(hits)))
    while candidate_indexes and len(selected_indexes) < final_k:
        best_index = None
        best_score = -10**9
        for index in candidate_indexes:
            vector = hits[index].get("vector") or []
            redundancy = 0.0
            if vector and selected_indexes:
                redundancy = max(
                    cosine_similarity(vector, hits[selected_index].get("vector") or [])
                    for selected_index in selected_indexes
                )
            mmr_score = mmr_lambda * relevance(index) - (1.0 - mmr_lambda) * redundancy
            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index
        if best_index is None:
            break
        selected_indexes.append(best_index)
        candidate_indexes.remove(best_index)

    selected_indexes.sort()
    return [hits[index] for index in selected_indexes]


async def _compress_hit_sentences(
    settings: Settings,
    question: str,
    hit: dict[str, Any],
    *,
    max_sentences: int,
    max_chars: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    original_text = normalize_space(str(hit.get("chunk_text") or ""))
    sentences = _split_sentences(original_text)
    if not sentences:
        compressed_text = _bounded_text(original_text, max_chars)
        compressed = {**hit, "chunk_text": compressed_text, "snippet": _bounded_text(compressed_text, 240)}
        return compressed, {
            "sentences_seen": 0,
            "sentences_kept": 0,
            "raw_chars": len(original_text),
            "compressed_chars": len(compressed_text),
        }

    sentence_embedding_dimensions = settings.local_vector_dimensions
    question_vector = local_embed_text(question, sentence_embedding_dimensions)
    sentence_vectors = [local_embed_text(sentence, sentence_embedding_dimensions) for sentence in sentences]
    question_terms = _tokenize_for_overlap(question)

    scored: list[tuple[int, float, str]] = []
    for index, (sentence, vector) in enumerate(zip(sentences, sentence_vectors)):
        embedding_score = cosine_similarity(question_vector, vector)
        sentence_terms = _tokenize_for_overlap(sentence)
        overlap = len(question_terms & sentence_terms) / max(len(question_terms), 1)
        number_bonus = 0.035 if re.search(r"\d|%|score|latency|accuracy|mAP|F1|MRR|Success", sentence, re.I) else 0.0
        score = 0.82 * embedding_score + 0.18 * overlap + number_bonus
        scored.append((index, score, sentence))

    selected = sorted(scored, key=lambda item: item[1], reverse=True)[:max_sentences]
    selected = sorted(selected, key=lambda item: item[0])
    compressed_text = _bounded_text(" ".join(sentence for _, _, sentence in selected), max_chars)
    if not compressed_text:
        compressed_text = _bounded_text(original_text, max_chars)

    compressed = {
        **hit,
        "chunk_text": compressed_text,
        "snippet": _bounded_text(compressed_text, 240),
        "compression": {
            "raw_chars": len(original_text),
            "compressed_chars": len(compressed_text),
            "sentences_seen": len(sentences),
            "sentences_kept": len(selected),
        },
    }
    return compressed, {
        "sentences_seen": len(sentences),
        "sentences_kept": len(selected),
        "raw_chars": len(original_text),
        "compressed_chars": len(compressed_text),
        "sentence_embedding_backend": "local_hash_embedding",
    }


async def _mmr_contextual_compress_hits(
    settings: Settings,
    question: str,
    hits: list[dict[str, Any]],
    *,
    predicted_category: str,
    mmr_lambda: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    final_k = FINAL_TOP_K_BY_CLASS.get(predicted_category, 6)
    sentences_per_chunk = SENTENCES_PER_CHUNK_BY_CLASS.get(predicted_category, 2)
    max_chars_per_chunk = 360 if predicted_category == "summary_core" else 460
    selected_hits = _mmr_select_hits(hits, final_k, mmr_lambda)

    compressed_hits: list[dict[str, Any]] = []
    stats = {
        "retrieved_hit_count": len(hits),
        "selected_hit_count": len(selected_hits),
        "sentences_seen": 0,
        "sentences_kept": 0,
        "raw_context_chars": sum(len(normalize_space(str(hit.get("chunk_text") or ""))) for hit in selected_hits),
        "compressed_context_chars": 0,
        "mmr_lambda": mmr_lambda,
        "sentences_per_chunk": sentences_per_chunk,
    }
    for hit in selected_hits:
        compressed, hit_stats = await _compress_hit_sentences(
            settings,
            question,
            hit,
            max_sentences=sentences_per_chunk,
            max_chars=max_chars_per_chunk,
        )
        compressed_hits.append(compressed)
        stats["sentences_seen"] += int(hit_stats["sentences_seen"])
        stats["sentences_kept"] += int(hit_stats["sentences_kept"])
        stats["compressed_context_chars"] += int(hit_stats["compressed_chars"])

    raw_chars = max(int(stats["raw_context_chars"]), 1)
    stats["compression_ratio"] = round(float(stats["compressed_context_chars"]) / raw_chars, 4)
    return compressed_hits, stats


async def compressed_answer_question(
    settings: Settings,
    question: str,
    *,
    paper_id: int,
    predicted_category: str,
    retrieve_top_k: int,
    mmr_lambda: float,
) -> dict[str, Any]:
    started_perf = perf_counter()
    retrieval_started = perf_counter()
    retrieved_hits = await search_relevant_chunks(
        settings,
        question,
        paper_id=paper_id,
        source="all",
        days=None,
        top_k=retrieve_top_k,
    )
    retrieval_latency_ms = int((perf_counter() - retrieval_started) * 1000)
    if not retrieved_hits:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "used_chunks": 0,
            "_telemetry": {
                "status": "no_relevant_hits",
                "retrieval_latency_ms": retrieval_latency_ms,
                "compression_latency_ms": 0,
                "generation_latency_ms": 0,
                "total_latency_ms": int((perf_counter() - started_perf) * 1000),
                "hit_count": 0,
                "citation_count": 0,
                "used_chunks": 0,
                "answer_mode": "none",
                "compression": {},
            },
        }

    compression_started = perf_counter()
    compressed_hits, compression_stats = await _mmr_contextual_compress_hits(
        settings,
        question,
        retrieved_hits,
        predicted_category=predicted_category,
        mmr_lambda=mmr_lambda,
    )
    compression_latency_ms = int((perf_counter() - compression_started) * 1000)

    scope_refusal = _scope_refusal_reason(question, compressed_hits)
    if scope_refusal:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "used_chunks": len(compressed_hits),
            "_telemetry": {
                "status": "scope_refused_pre",
                "failure_reason": scope_refusal,
                "retrieval_latency_ms": retrieval_latency_ms,
                "compression_latency_ms": compression_latency_ms,
                "generation_latency_ms": 0,
                "total_latency_ms": int((perf_counter() - started_perf) * 1000),
                "hit_count": len(compressed_hits),
                "citation_count": 0,
                "used_chunks": len(compressed_hits),
                "answer_mode": "none",
                "compression": compression_stats,
            },
        }

    generation_started = perf_counter()
    llm_result = await llm_rag_answer(settings, question, compressed_hits)
    answer = normalize_space(str(llm_result.get("answer") or ""))
    token_usage = dict(llm_result.get("usage") or {})
    generation_latency_ms = int((perf_counter() - generation_started) * 1000)
    answer_mode = "openai" if answer else "fallback"

    scope_refusal = _scope_refusal_reason(question, compressed_hits, answer=answer)
    if scope_refusal:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "used_chunks": len(compressed_hits),
            "_telemetry": {
                "status": "scope_refused_post",
                "failure_reason": scope_refusal,
                "retrieval_latency_ms": retrieval_latency_ms,
                "compression_latency_ms": compression_latency_ms,
                "generation_latency_ms": generation_latency_ms,
                "total_latency_ms": int((perf_counter() - started_perf) * 1000),
                "hit_count": len(compressed_hits),
                "citation_count": 0,
                "used_chunks": len(compressed_hits),
                "answer_mode": answer_mode,
                "token_usage": token_usage,
                "compression": compression_stats,
            },
        }

    citations = [
        {
            "rank": index,
            "paper_id": hit.get("id"),
            "title": hit.get("title"),
            "page_from": hit.get("page_from"),
            "page_to": hit.get("page_to"),
            "score": hit.get("semantic_score"),
            "snippet": hit.get("snippet"),
            "url": hit.get("url"),
            "pdf_url": hit.get("pdf_url"),
        }
        for index, hit in enumerate(compressed_hits, start=1)
    ]
    return {
        "answer": answer,
        "citations": citations,
        "used_chunks": len(compressed_hits),
        "_telemetry": {
            "status": "answered",
            "retrieval_latency_ms": retrieval_latency_ms,
            "compression_latency_ms": compression_latency_ms,
            "generation_latency_ms": generation_latency_ms,
            "total_latency_ms": int((perf_counter() - started_perf) * 1000),
            "hit_count": len(compressed_hits),
            "citation_count": len(citations),
            "used_chunks": len(compressed_hits),
            "answer_mode": answer_mode,
            "token_usage": token_usage,
            "compression": compression_stats,
        },
    }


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
        "classifier_type": "embedding_centroid_oof_v1",
        "fold_count": fold_count,
        "oof_accuracy": _ratio(correct, total),
        "avg_confidence": round(confidence_sum / total, 4) if total else 0.0,
        "predicted_counts": dict(predicted_counts),
        "confusion_matrix": confusion,
    }


def _build_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    experiment = payload["experiment"]
    classifier = payload["classifier"]
    experiment_label = str(payload.get("experiment_label") or "EXP7")
    lines = [
        f"# {experiment_label} MMR + Contextual Compression Test",
        "",
        f"- Policy: `{payload['policy_name']}`",
        f"- Classifier: `{classifier['classifier_type']}`",
        f"- OOF classifier accuracy: `{classifier['oof_accuracy']}`",
        f"- Summary prompt: `{PROMPT_BY_CLASS['summary_core']}`",
        f"- Application prompt: `{PROMPT_BY_CLASS['industry_application']}`",
        f"- Retrieve top-k before MMR: `{payload['retrieve_top_k']}`",
        f"- Final top-k after MMR: summary `{FINAL_TOP_K_BY_CLASS['summary_core']}`, application `{FINAL_TOP_K_BY_CLASS['industry_application']}`",
        f"- Sentence compression: summary `{SENTENCES_PER_CHUNK_BY_CLASS['summary_core']}` sentence/chunk, application `{SENTENCES_PER_CHUNK_BY_CLASS['industry_application']}` sentences/chunk",
        f"- MMR lambda: `{payload['mmr_lambda']}`",
        "- Irrelevant route: immediate safe refusal",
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
    return "\n".join(lines)


async def main() -> None:
    args = parse_args()
    settings = Settings()
    if not settings.openai_api_key:
        raise SystemExit("EXP7 router test requires OPENAI_API_KEY in the current runtime.")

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
    backend_key, _, _, vectors = await embed_texts(settings, [item["question_text"] for item in cleaned_questions])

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
        prediction = predictions_by_qid[int(question["id"])]
        predicted_category = str(prediction["predicted_category"])

        if predicted_category == "related_but_irrelevant":
            answer_text = "논문 본문 근거가 부족합니다."
            abstained = True
            return {
                "benchmark_question_id": int(question["id"]),
                "paper_id": int(question["paper_id"]),
                "category": question.get("category"),
                "predicted_category": predicted_category,
                "expected_answerable": bool(question.get("expected_answerable")),
                "status": "failed" if bool(question.get("expected_answerable")) else "passed",
                "question_text": question.get("question_text"),
                "answer_text": answer_text,
                "citation_count": 0,
                "used_chunks": 0,
                "latency_ms": 0,
                "metrics": {
                    "abstained": abstained,
                    "concise_pass": True,
                    "grounded_pass": False if bool(question.get("expected_answerable")) else True,
                    "answer_mode": "routed_irrelevant_skip",
                    "classifier_confidence": prediction["confidence"],
                    "classifier_scores": prediction["scores"],
                    "token_usage": {},
                },
            }

        routed_settings = summary_settings if predicted_category == "summary_core" else application_settings

        async with semaphore:
            started = perf_counter()
            result = await compressed_answer_question(
                routed_settings,
                str(question.get("question_text") or ""),
                paper_id=int(question["paper_id"]),
                predicted_category=predicted_category,
                retrieve_top_k=int(args.retrieve_top_k),
                mmr_lambda=float(args.mmr_lambda),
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
                "compression": telemetry.get("compression") or {},
                "retrieval_latency_ms": telemetry.get("retrieval_latency_ms"),
                "compression_latency_ms": telemetry.get("compression_latency_ms"),
                "generation_latency_ms": telemetry.get("generation_latency_ms"),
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
        "experiment_label": str(args.policy_name).split("_", 1)[0].upper(),
        "classifier": classifier_summary,
        "baseline": baseline_summary,
        "experiment": experiment,
        "items_path": f"reports/{args.output_prefix}-items.json",
        "backend_key": backend_key,
        "router_prompts": PROMPT_BY_CLASS,
        "retrieve_top_k": int(args.retrieve_top_k),
        "final_top_k_by_class": FINAL_TOP_K_BY_CLASS,
        "sentences_per_chunk_by_class": SENTENCES_PER_CHUNK_BY_CLASS,
        "mmr_lambda": float(args.mmr_lambda),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    items_path = REPORTS_DIR / f"{args.output_prefix}-items.json"
    json_path = REPORTS_DIR / f"{args.output_prefix}-summary.json"
    md_path = REPORTS_DIR / f"{args.output_prefix}-summary.md"
    classifier_path = REPORTS_DIR / f"{args.output_prefix}-classifier-predictions.json"

    items_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(payload), encoding="utf-8")
    classifier_path.write_text(json.dumps(classifier_predictions, ensure_ascii=False, indent=2), encoding="utf-8")

    print(str(json_path))
    print(str(md_path))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
