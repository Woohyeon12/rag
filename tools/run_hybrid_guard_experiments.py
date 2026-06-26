from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.services.helpers import matches_query_text, normalize_space
from app.services.rag import (
    _insufficient_evidence_answer,
    _scope_refusal_reason,
    fallback_rag_answer,
    llm_rag_answer,
)
from app.services.rag_benchmark import _is_abstention, _is_concise
from app.services.repository import get_paper, list_benchmark_questions, list_chunk_embeddings_for_search
from app.services.vector_search import cosine_similarity, embed_texts


APPDATA_DIR = Path.home() / "AppData" / "Local" / "PaperRadar"
DEFAULT_ENV_FILE = APPDATA_DIR / ".env"
DEFAULT_DB_PATH = APPDATA_DIR / "papers.db"
REPORT_DIR = ROOT / "reports" / "retrieval-guard"


@dataclass(slots=True)
class RetrievalConfig:
    name: str
    lexical_alpha: float
    phrase_bonus: float


@dataclass(slots=True)
class ThresholdConfig:
    name: str
    top1_floor: float
    top1_soft: float
    min_gap: float
    min_lexical: float


RETRIEVAL_VARIANTS = [
    RetrievalConfig(name="dense_baseline", lexical_alpha=0.0, phrase_bonus=0.0),
    RetrievalConfig(name="hybrid_balanced", lexical_alpha=0.10, phrase_bonus=0.02),
    RetrievalConfig(name="hybrid_strong", lexical_alpha=0.18, phrase_bonus=0.04),
]


THRESHOLD_VARIANTS = [
    ThresholdConfig(name="no_threshold", top1_floor=0.0, top1_soft=0.0, min_gap=0.0, min_lexical=0.0),
    ThresholdConfig(name="medium_threshold", top1_floor=0.28, top1_soft=0.34, min_gap=0.012, min_lexical=0.12),
    ThresholdConfig(name="high_threshold", top1_floor=0.33, top1_soft=0.38, min_gap=0.020, min_lexical=0.16),
]


def build_settings() -> Settings:
    os.environ["PAPER_RADAR_ENV_FILE"] = str(DEFAULT_ENV_FILE)
    os.environ["PAPER_DB_PATH"] = str(DEFAULT_DB_PATH)
    return Settings()


def mixed_query_tokens(query: str) -> list[str]:
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "using",
        "paper",
        "논문",
        "방법",
        "결과",
        "질문",
        "실제",
        "대한",
        "무엇",
        "무슨",
        "어떤",
        "인가",
        "있나",
        "있는가",
        "했는가",
        "사용",
        "기준",
        "평가",
    }
    output: list[str] = []
    seen: set[str] = set()
    for token in re_tokens(normalize_space(query).lower()):
        if len(token) < 2 or token in stopwords or token in seen:
            continue
        seen.add(token)
        output.append(token)
    return output


def re_tokens(text: str) -> list[str]:
    import re

    return re.findall(r"[가-힣a-z0-9][가-힣a-z0-9._+-]*", text)


def lexical_support(question: str, item: dict[str, Any]) -> float:
    tokens = mixed_query_tokens(question)
    if not tokens:
        return 0.0
    title = normalize_space(str(item.get("title") or "")).lower()
    summary = normalize_space(str(item.get("summary") or "")).lower()
    chunk = normalize_space(str(item.get("chunk_text") or "")).lower()

    def overlap_ratio(field: str) -> float:
        if not field:
            return 0.0
        matched = sum(1 for token in tokens if token in field)
        return matched / len(tokens)

    phrase = normalize_space(question).lower()
    phrase_hit = 1.0 if phrase and phrase in " ".join([title, summary, chunk]) else 0.0
    chunk_ratio = overlap_ratio(chunk)
    title_ratio = overlap_ratio(title)
    summary_ratio = overlap_ratio(summary)
    score = (chunk_ratio * 0.6) + (title_ratio * 0.25) + (summary_ratio * 0.15)
    return min(1.0, score + (0.1 * phrase_hit))


async def retrieve_hits(
    settings: Settings,
    question: str,
    paper_id: int,
    retrieval: RetrievalConfig,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    backend_key, _, _, vectors = await embed_texts(settings, [normalize_space(question)])
    query_vector = vectors[0]
    candidates = list_chunk_embeddings_for_search(
        settings,
        backend_key,
        paper_id=paper_id,
        source="all",
        days=None,
        limit=5000,
        sort="recent",
    )

    scored: list[dict[str, Any]] = []
    for item in candidates:
        vector = item.get("vector") or []
        if not vector:
            continue
        dense_score = cosine_similarity(query_vector, vector)
        lex_score = lexical_support(question, item)
        phrase_hit = 1.0 if matches_query_text(question, item.get("chunk_text"), item.get("title"), item.get("summary")) else 0.0
        final_score = dense_score + (retrieval.lexical_alpha * lex_score) + (retrieval.phrase_bonus * phrase_hit)
        scored.append(
            {
                **item,
                "semantic_score": round(dense_score, 4),
                "lexical_score": round(lex_score, 4),
                "hybrid_score": round(final_score, 4),
            }
        )

    scored.sort(
        key=lambda item: (
            item.get("hybrid_score", 0.0),
            item.get("semantic_score", 0.0),
            item.get("citation_count") or 0,
            item.get("chunk_index") or 0,
        ),
        reverse=True,
    )
    return scored[:top_k]


def threshold_refusal_reason(hits: list[dict[str, Any]], threshold: ThresholdConfig) -> str | None:
    if threshold.name == "no_threshold":
        return None
    if not hits:
        return "threshold:no_hits"
    top1 = float(hits[0].get("hybrid_score") or 0.0)
    top2 = float(hits[1].get("hybrid_score") or 0.0) if len(hits) > 1 else 0.0
    gap = top1 - top2
    lexical_top1 = float(hits[0].get("lexical_score") or 0.0)
    if top1 < threshold.top1_floor:
        return f"threshold:top1<{threshold.top1_floor}"
    if top1 < threshold.top1_soft and gap < threshold.min_gap and lexical_top1 < threshold.min_lexical:
        return f"threshold:soft(top1={top1:.3f},gap={gap:.3f},lex={lexical_top1:.3f})"
    return None


async def answer_with_custom_retrieval(
    settings: Settings,
    *,
    question: str,
    paper_id: int,
    retrieval: RetrievalConfig,
    threshold: ThresholdConfig,
    top_k: int,
) -> dict[str, Any]:
    retrieval_started = perf_counter()
    hits = await retrieve_hits(settings, question, paper_id, retrieval, top_k=top_k)
    retrieval_latency_ms = int((perf_counter() - retrieval_started) * 1000)
    if not hits:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "status": "no_hits",
            "used_chunks": 0,
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": 0,
            "latency_ms": retrieval_latency_ms,
            "threshold_reason": "no_hits",
        }

    scope_reason = _scope_refusal_reason(question, hits)
    threshold_reason = threshold_refusal_reason(hits, threshold)
    if scope_reason or threshold_reason:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "status": "refused",
            "used_chunks": len(hits),
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": 0,
            "latency_ms": retrieval_latency_ms,
            "threshold_reason": threshold_reason,
            "scope_reason": scope_reason,
            "top1_score": float(hits[0].get("hybrid_score") or 0.0),
            "top1_lexical": float(hits[0].get("lexical_score") or 0.0),
        }

    generation_started = perf_counter()
    answer = ""
    answer_mode = "fallback"
    if settings.openai_api_key:
        try:
            llm_result = await llm_rag_answer(settings, question, hits)
            answer = str(llm_result.get("answer") or "")
            if answer:
                answer_mode = "openai"
        except Exception:
            answer = ""
    if not answer:
        answer = fallback_rag_answer(settings, question, hits)
        answer_mode = "fallback"
    generation_latency_ms = int((perf_counter() - generation_started) * 1000)

    post_scope_reason = _scope_refusal_reason(question, hits, answer=answer)
    if post_scope_reason:
        return {
            "answer": _insufficient_evidence_answer(),
            "citations": [],
            "status": "refused_post",
            "used_chunks": len(hits),
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": generation_latency_ms,
            "latency_ms": retrieval_latency_ms + generation_latency_ms,
            "scope_reason": post_scope_reason,
            "top1_score": float(hits[0].get("hybrid_score") or 0.0),
            "top1_lexical": float(hits[0].get("lexical_score") or 0.0),
        }

    citations = [
        {
            "paper_id": hit.get("id"),
            "title": hit.get("title"),
            "page_from": hit.get("page_from"),
            "page_to": hit.get("page_to"),
            "score": hit.get("hybrid_score"),
            "lexical_score": hit.get("lexical_score"),
        }
        for hit in hits
    ]
    return {
        "answer": answer,
        "citations": citations,
        "status": "answered",
        "used_chunks": len(hits),
        "retrieval_latency_ms": retrieval_latency_ms,
        "generation_latency_ms": generation_latency_ms,
        "latency_ms": retrieval_latency_ms + generation_latency_ms,
        "answer_mode": answer_mode,
        "top1_score": float(hits[0].get("hybrid_score") or 0.0),
        "top1_lexical": float(hits[0].get("lexical_score") or 0.0),
    }


def grouped_positive_sample(questions: list[dict[str, Any]], per_category: int) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in questions:
        by_category[str(item.get("category") or "unknown")].append(item)
    sampled: list[dict[str, Any]] = []
    for category in sorted(by_category):
        rows = by_category[category]
        paper_buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            paper_buckets[int(row["paper_id"])].append(row)
        paper_ids = sorted(paper_buckets)
        index = 0
        chosen: list[dict[str, Any]] = []
        while len(chosen) < per_category and paper_ids:
            paper_id = paper_ids[index % len(paper_ids)]
            bucket = paper_buckets[paper_id]
            if bucket:
                chosen.append(bucket.pop(0))
            if all(not bucket for bucket in paper_buckets.values()):
                break
            index += 1
        sampled.extend(chosen[:per_category])
    return sampled


def build_negative_questions(positive_sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    templates = [
        "이 논문이 실제 상용 서비스에 배포되어 운영된 사례를 보고하는가?",
        "이 논문이 실제 고객 수나 일일 활성 사용자 수를 공개하는가?",
        "이 논문이 연간 라이선스 비용이나 운영비를 제시하는가?",
    ]
    negatives: list[dict[str, Any]] = []
    seen_papers: set[int] = set()
    for index, item in enumerate(positive_sample):
        paper_id = int(item["paper_id"])
        if paper_id in seen_papers:
            continue
        seen_papers.add(paper_id)
        negatives.append(
            {
                "paper_id": paper_id,
                "category": "synthetic_negative",
                "question_type": "synthetic_negative",
                "question_text": templates[index % len(templates)],
                "expected_answerable": False,
                "source_question_id": int(item["id"]),
            }
        )
    return negatives


async def evaluate_variant(
    settings: Settings,
    *,
    retrieval: RetrievalConfig,
    threshold: ThresholdConfig,
    positive_questions: list[dict[str, Any]],
    negative_questions: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for question in [*positive_questions, *negative_questions]:
        result = await answer_with_custom_retrieval(
            settings,
            question=str(question["question_text"]),
            paper_id=int(question["paper_id"]),
            retrieval=retrieval,
            threshold=threshold,
            top_k=top_k,
        )
        answer_text = normalize_space(str(result.get("answer") or ""))
        abstained = _is_abstention(answer_text)
        citation_count = len(result.get("citations") or [])
        used_chunks = int(result.get("used_chunks") or 0)
        expect_answerable = bool(question.get("expected_answerable"))
        if expect_answerable:
            passed = (not abstained) and citation_count > 0 and used_chunks > 0
            grounded_pass = citation_count > 0 and not abstained
        else:
            passed = abstained
            grounded_pass = abstained
        items.append(
            {
                "paper_id": int(question["paper_id"]),
                "category": str(question.get("category") or "unknown"),
                "expected_answerable": expect_answerable,
                "question_text": str(question["question_text"]),
                "status": str(result.get("status") or "unknown"),
                "passed": passed,
                "grounded_pass": grounded_pass,
                "abstained": abstained,
                "concise_pass": _is_concise(answer_text),
                "citation_count": citation_count,
                "used_chunks": used_chunks,
                "latency_ms": int(result.get("latency_ms") or 0),
                "retrieval_latency_ms": int(result.get("retrieval_latency_ms") or 0),
                "generation_latency_ms": int(result.get("generation_latency_ms") or 0),
                "top1_score": float(result.get("top1_score") or 0.0),
                "top1_lexical": float(result.get("top1_lexical") or 0.0),
                "threshold_reason": result.get("threshold_reason"),
                "scope_reason": result.get("scope_reason"),
            }
        )

    positives = [item for item in items if item["expected_answerable"]]
    negatives = [item for item in items if not item["expected_answerable"]]
    summary = {
        "retrieval": asdict(retrieval),
        "threshold": asdict(threshold),
        "question_count": len(items),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "positive_accuracy": round(sum(1 for item in positives if item["passed"]) / len(positives), 4) if positives else None,
        "negative_abstain_rate": round(sum(1 for item in negatives if item["abstained"]) / len(negatives), 4) if negatives else None,
        "grounding_rate": round(sum(1 for item in items if item["grounded_pass"]) / len(items), 4) if items else None,
        "concise_rate": round(sum(1 for item in items if item["concise_pass"]) / len(items), 4) if items else None,
        "citation_rate": round(sum(1 for item in items if item["citation_count"] > 0) / len(items), 4) if items else None,
        "avg_latency_ms": round(mean([item["latency_ms"] for item in items]), 1) if items else 0.0,
        "avg_retrieval_latency_ms": round(mean([item["retrieval_latency_ms"] for item in items]), 1) if items else 0.0,
        "avg_generation_latency_ms": round(mean([item["generation_latency_ms"] for item in items]), 1) if items else 0.0,
        "overall_score": None,
        "category_breakdown": {},
        "threshold_trigger_count": sum(1 for item in items if item.get("threshold_reason")),
    }
    if summary["positive_accuracy"] is not None and summary["negative_abstain_rate"] is not None:
        summary["overall_score"] = round(
            summary["positive_accuracy"] * 0.7
            + summary["negative_abstain_rate"] * 0.2
            + (summary["grounding_rate"] or 0.0) * 0.1,
            4,
        )

    category_breakdown: dict[str, dict[str, int]] = {}
    for item in items:
        bucket = category_breakdown.setdefault(item["category"], {"total": 0, "passed": 0, "failed": 0})
        bucket["total"] += 1
        bucket["passed" if item["passed"] else "failed"] += 1
    summary["category_breakdown"] = category_breakdown
    summary["items"] = items
    return summary


def write_report(report: dict[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "latest-hybrid-guard.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Hybrid Retrieval + Guard Threshold 실험",
        "",
        f"- 기준 DB: `{report['db_path']}`",
        f"- 본문 질문 가능한 샘플: `{report['positive_count']}문항`",
        f"- 합성 거절 샘플: `{report['negative_count']}문항`",
        "",
        "## Hybrid Retrieval",
    ]
    for row in report["hybrid_ranked"]:
        lines.append(
            f"- `{row['retrieval']['name']}`: positive `{row['positive_accuracy']}`, negative abstain `{row['negative_abstain_rate']}`, "
            f"grounding `{row['grounding_rate']}`, avg latency `{row['avg_latency_ms']}ms`, overall `{row['overall_score']}`"
        )
    lines.append("")
    lines.append("## Guard Threshold")
    for row in report["threshold_ranked"]:
        lines.append(
            f"- `{row['threshold']['name']}`: positive `{row['positive_accuracy']}`, negative abstain `{row['negative_abstain_rate']}`, "
            f"threshold triggers `{row['threshold_trigger_count']}`, avg latency `{row['avg_latency_ms']}ms`, overall `{row['overall_score']}`"
        )
    lines.append("")
    lines.append("## 최종 추천")
    winner = report["final_recommendation"]
    lines.append(
        f"- retrieval `{winner['retrieval']['name']}`, threshold `{winner['threshold']['name']}`, "
        f"positive `{winner['positive_accuracy']}`, negative abstain `{winner['negative_abstain_rate']}`, overall `{winner['overall_score']}`"
    )
    (REPORT_DIR / "latest-hybrid-guard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


async def async_main(args: argparse.Namespace) -> None:
    settings = build_settings()
    questions = list_benchmark_questions(settings, indexed_only=True, limit=5000)
    positive_questions = grouped_positive_sample(questions, per_category=args.per_category)
    negative_questions = build_negative_questions(positive_questions)

    hybrid_results = []
    for retrieval in RETRIEVAL_VARIANTS:
        hybrid_results.append(
            await evaluate_variant(
                settings,
                retrieval=retrieval,
                threshold=THRESHOLD_VARIANTS[0],
                positive_questions=positive_questions,
                negative_questions=negative_questions,
                top_k=args.top_k,
            )
        )
    hybrid_ranked = sorted(
        hybrid_results,
        key=lambda item: (
            item["overall_score"] or 0.0,
            item["positive_accuracy"] or 0.0,
            item["negative_abstain_rate"] or 0.0,
            -(item["avg_latency_ms"] or 0.0),
        ),
        reverse=True,
    )
    best_retrieval_name = hybrid_ranked[0]["retrieval"]["name"]
    best_retrieval = next(item for item in RETRIEVAL_VARIANTS if item.name == best_retrieval_name)

    threshold_results = []
    for threshold in THRESHOLD_VARIANTS:
        threshold_results.append(
            await evaluate_variant(
                settings,
                retrieval=best_retrieval,
                threshold=threshold,
                positive_questions=positive_questions,
                negative_questions=negative_questions,
                top_k=args.top_k,
            )
        )
    threshold_ranked = sorted(
        threshold_results,
        key=lambda item: (
            item["overall_score"] or 0.0,
            item["negative_abstain_rate"] or 0.0,
            item["positive_accuracy"] or 0.0,
            -(item["avg_latency_ms"] or 0.0),
        ),
        reverse=True,
    )

    report = {
        "db_path": str(settings.database_path),
        "openai_model": settings.openai_model,
        "top_k": args.top_k,
        "positive_count": len(positive_questions),
        "negative_count": len(negative_questions),
        "hybrid_ranked": hybrid_ranked,
        "threshold_ranked": threshold_ranked,
        "final_recommendation": threshold_ranked[0],
    }
    write_report(report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run hybrid retrieval and guard-threshold experiments.")
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
