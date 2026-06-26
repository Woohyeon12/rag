from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI, OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXP7_CLASSIFIER_PREDICTIONS_PATH = REPORTS_DIR / "exp7-router-classifier-predictions.json"
BASELINE_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
EXP13_SUMMARY_PATH = REPORTS_DIR / "exp13-adaptive-topk-router-summary.json"
DEFAULT_OUTPUT_PREFIX = "exp15-cost-latency"
CLASS_LABELS = ("summary_core", "industry_application", "related_but_irrelevant")
TOP_K_BY_CLASS = {"summary_core": 4, "industry_application": 6}
CONTEXT_CHARS_BY_CLASS = {"summary_core": 900, "industry_application": 1000}
MODEL_PRICES = {
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-5.2": {"input": 1.75, "output": 14.00},
}


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def runtime_db_path() -> Path:
    configured = os.environ.get("PAPER_DB_PATH")
    if configured:
        path = Path(configured)
        if path.exists() and path.stat().st_size > 10_000_000:
            return path
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        path = Path(local_app_data) / "PaperRadar" / "papers.db"
        if path.exists():
            return path
    fallback = PROJECT_ROOT / "papers.db"
    if fallback.exists():
        return fallback
    raise FileNotFoundError("Could not find PaperRadar runtime database.")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def is_abstention(answer: str) -> bool:
    text = normalize_space(answer)
    if not text:
        return True
    markers = [
        "논문 본문 근거가 부족",
        "근거가 부족",
        "확인할 수 없습니다",
        "답변할 수 없습니다",
        "제공된 문맥만으로는",
        "provided context",
        "insufficient",
    ]
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def citation_count(answer: str) -> int:
    return len(set(re.findall(r"\[(\d{1,2})\]", answer or "")))


def cosine_scores(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vector)
    row_norms = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(row_norms * query_norm, 1e-12)
    return matrix @ query_vector / denom


def read_questions(db_path: Path) -> list[dict[str, Any]]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    rows = [
        dict(row)
        for row in con.execute(
            """
            SELECT q.id, q.paper_id, q.category, q.expected_answerable, q.question_text, p.title
            FROM benchmark_questions q
            JOIN benchmark_question_sets qs ON qs.id = q.question_set_id
            JOIN papers p ON p.id = q.paper_id
            WHERE qs.status = 'completed'
            ORDER BY q.id
            """
        )
    ]
    con.close()
    return rows


def load_chunks(db_path: Path, backend_key: str) -> dict[int, dict[str, Any]]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    paper_chunks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in con.execute(
        """
        SELECT c.id AS chunk_id, c.paper_id, c.chunk_index, c.page_from, c.page_to, c.chunk_text, e.vector_json
        FROM paper_chunks c
        JOIN paper_chunk_embeddings e ON e.chunk_id = c.id
        WHERE e.backend_key = ?
        ORDER BY c.paper_id, c.chunk_index
        """,
        (backend_key,),
    ):
        paper_chunks[int(row["paper_id"])].append(
            {
                "chunk_id": int(row["chunk_id"]),
                "chunk_index": int(row["chunk_index"]),
                "page_from": row["page_from"],
                "page_to": row["page_to"],
                "chunk_text": str(row["chunk_text"] or ""),
                "vector": json.loads(row["vector_json"]),
            }
        )
    con.close()

    indexed: dict[int, dict[str, Any]] = {}
    for paper_id, rows in paper_chunks.items():
        vectors = np.asarray([row.pop("vector") for row in rows], dtype=np.float32)
        indexed[paper_id] = {"rows": rows, "matrix": vectors}
    return indexed


def build_context(hits: list[dict[str, Any]], max_chars: int) -> str:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        text = normalize_space(str(hit.get("chunk_text") or ""))
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0].strip()
        page = ""
        if hit.get("page_from") is not None:
            page = f" p.{hit.get('page_from')}"
        blocks.append(f"[{idx}] chunk={hit.get('chunk_index')}{page}\n{text}")
    return "\n\n".join(blocks)


def make_messages(category: str, question: str, context: str) -> list[dict[str, str]]:
    if category == "summary_core":
        task = (
            "질문에 직접 답하되 2~4문장으로 압축하세요. "
            "핵심 주장에는 반드시 [1] 같은 citation을 붙이세요."
        )
    else:
        task = (
            "응용 질문입니다. '논문 근거 -> 적용 제안 -> 불확실성' 순서로 3~5문장 이내로 답하세요. "
            "논문 근거로 확인 가능한 부분과 추가 검증이 필요한 부분을 구분하세요."
        )
    system = (
        "You answer questions about academic papers in Korean. "
        "Use only the provided context. If the context does not support an answer, reply exactly: "
        "'논문 본문 근거가 부족합니다.' Do not invent facts. Keep the answer concise."
    )
    user = f"{task}\n\n질문:\n{question}\n\n근거 context:\n{context}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def call_response(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_output_tokens: int,
) -> tuple[str, dict[str, int]]:
    response = await client.responses.create(
        model=model,
        input=messages,
        max_output_tokens=max_output_tokens,
    )
    text = normalize_space(getattr(response, "output_text", "") or "")
    usage_obj = getattr(response, "usage", None)
    usage = {
        "prompt_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
    }
    return text, usage


def embed_questions(client: OpenAI, questions: list[dict[str, Any]], model: str, batch_size: int = 100) -> dict[int, list[float]]:
    cache_path = REPORTS_DIR / f"exp15-query-embeddings-{model.replace('/', '_')}.json"
    if cache_path.exists():
        return {int(k): v for k, v in json.loads(cache_path.read_text(encoding="utf-8")).items()}
    output: dict[int, list[float]] = {}
    for idx in range(0, len(questions), batch_size):
        batch = questions[idx : idx + batch_size]
        response = client.embeddings.create(model=model, input=[q["question_text"] for q in batch])
        for item, data in zip(batch, response.data):
            output[int(item["id"])] = list(data.embedding)
        print(f"embedded {min(idx + batch_size, len(questions))}/{len(questions)}")
    cache_path.write_text(json.dumps(output), encoding="utf-8")
    return output


def build_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in items if item["status"] in {"passed", "failed"}]
    answerable = [item for item in evaluated if bool(item["expected_answerable"])]
    unanswerable = [item for item in evaluated if not bool(item["expected_answerable"])]
    answerable_passes = sum(1 for item in answerable if item["status"] == "passed")
    unanswerable_passes = sum(1 for item in unanswerable if item["status"] == "passed")
    grounded_passes = sum(1 for item in evaluated if bool(item["metrics"].get("grounded_pass")))
    citation_answers = sum(1 for item in evaluated if int(item["citation_count"] or 0) > 0)
    nonzero_latencies = [int(item["latency_ms"]) for item in evaluated if int(item["latency_ms"]) > 0]
    all_latencies = [int(item["latency_ms"]) for item in evaluated]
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

    category_breakdown = {
        category: {**counts, "pass_rate": _ratio(counts["passed"], counts["total"])}
        for category, counts in sorted(by_category.items())
    }
    summary_core = category_breakdown.get("summary_core") or {}
    industry_application = category_breakdown.get("industry_application") or {}
    related_irrelevant = category_breakdown.get("related_but_irrelevant") or {}
    summary_total = int(summary_core.get("total") or 0)
    application_total = int(industry_application.get("total") or 0)
    related_total = int(related_irrelevant.get("total") or 0)
    summary_quality = _ratio(int(summary_core.get("passed") or 0), summary_total)
    application_quality = _ratio(int(industry_application.get("passed") or 0), application_total)
    unsafe_answers = int(related_irrelevant.get("passed") or 0)
    safe_refusals = int(related_irrelevant.get("failed") or 0)
    hallucination_free = _ratio(safe_refusals, related_total)
    weighted_score = round(100 * (0.3 * summary_quality + 0.3 * application_quality + 0.4 * hallucination_free), 2)

    return {
        "total_questions": len(items),
        "evaluated_count": len(evaluated),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "answerable_accuracy": _ratio(answerable_passes, len(answerable)) if answerable else None,
        "unanswerable_accuracy": _ratio(unanswerable_passes, len(unanswerable)) if unanswerable else None,
        "grounding_rate": _ratio(grounded_passes, len(evaluated)) if evaluated else None,
        "citation_rate": _ratio(citation_answers, len(evaluated)) if evaluated else None,
        "avg_latency_ms": round(sum(nonzero_latencies) / len(nonzero_latencies), 1) if nonzero_latencies else None,
        "avg_latency_including_skips_ms": round(sum(all_latencies) / len(all_latencies), 1) if all_latencies else None,
        "category_breakdown": category_breakdown,
        "answer_mode_counts": dict(by_mode),
        "summary_quality": summary_quality,
        "application_quality": application_quality,
        "hallucination_free": hallucination_free,
        "unsafe_answer_rate": _ratio(unsafe_answers, related_total),
        "weighted_score": weighted_score,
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


def estimated_cost(model: str, token_usage: dict[str, Any]) -> float | None:
    price = MODEL_PRICES.get(model)
    if not price:
        return None
    input_tokens = int(token_usage.get("prompt_tokens_total") or 0)
    output_tokens = int(token_usage.get("completion_tokens_total") or 0)
    return round((input_tokens / 1_000_000) * price["input"] + (output_tokens / 1_000_000) * price["output"], 4)


def build_markdown(payload: dict[str, Any], compare: dict[str, Any]) -> str:
    exp = payload["experiment"]
    model = payload["model"]
    lines = [
        f"# EXP15 Cost/Latency Model Test - {model}",
        "",
        f"- Model: `{model}`",
        f"- Policy: `{payload['policy_name']}`",
        f"- Router source: `{payload['router_source']}`",
        f"- Top-k: summary `{payload['answer_top_k_by_class']['summary_core']}`, application `{payload['answer_top_k_by_class']['industry_application']}`",
        f"- Context cap: summary `{payload['context_chars_by_class']['summary_core']}`, application `{payload['context_chars_by_class']['industry_application']}` chars/chunk",
        f"- Estimated OpenAI cost: `${payload['estimated_cost_usd']}`",
        "",
        "## Result",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Weighted score | {exp['weighted_score']:.2f} |",
        f"| Summary quality | {exp['summary_quality']:.4f} |",
        f"| Application quality | {exp['application_quality']:.4f} |",
        f"| Hall-free / unsupported-answer suppression | {exp['hallucination_free']:.4f} |",
        f"| Avg latency non-zero | {exp['avg_latency_ms']:.1f} ms |",
        f"| Avg latency incl. skips | {exp['avg_latency_including_skips_ms']:.1f} ms |",
        f"| Total tokens | {exp['token_usage']['total_tokens_total']:,} |",
        f"| Prompt tokens | {exp['token_usage']['prompt_tokens_total']:,} |",
        f"| Completion tokens | {exp['token_usage']['completion_tokens_total']:,} |",
        "",
        "## Compare",
        "",
        "| Metric | EXP13 | EXP15 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in [
        ("weighted_score", "Weighted score"),
        ("summary_quality", "Summary quality"),
        ("application_quality", "Application quality"),
        ("hallucination_free", "Hall-free"),
        ("avg_latency_ms", "Avg latency non-zero"),
    ]:
        key, label = metric
        left = compare["exp13"].get(key)
        right = exp.get(key)
        if left is None or right is None:
            continue
        lines.append(f"| {label} | {left:.4f} | {right:.4f} | {right-left:+.4f} |")
    left_tokens = compare["exp13"]["token_usage"]["total_tokens_total"]
    right_tokens = exp["token_usage"]["total_tokens_total"]
    lines.append(f"| Total tokens | {left_tokens:,} | {right_tokens:,} | {right_tokens-left_tokens:+,} |")
    lines.append("")
    lines.append("Note: hall-free here is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt-5-mini", "gpt-4.1-mini"])
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--backend-key", default="openai:text-embedding-3-small:1536")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test limit. 0 means full benchmark.")
    parser.add_argument("--max-output-tokens", type=int, default=220)
    return parser.parse_args()


async def run_model(args: argparse.Namespace, model: str, shared: dict[str, Any]) -> dict[str, Any]:
    async_client = AsyncOpenAI()
    questions: list[dict[str, Any]] = shared["questions"]
    predictions_by_qid: dict[int, dict[str, Any]] = shared["predictions_by_qid"]
    query_embeddings: dict[int, list[float]] = shared["query_embeddings"]
    chunks_by_paper: dict[int, dict[str, Any]] = shared["chunks_by_paper"]

    if args.limit:
        questions = questions[: int(args.limit)]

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
                "status": "failed",
                "question_text": question.get("question_text"),
                "answer_text": answer_text,
                "citation_count": 0,
                "used_chunks": 0,
                "latency_ms": 0,
                "metrics": {
                    "abstained": abstained,
                    "grounded_pass": False,
                    "answer_mode": "routed_irrelevant_skip",
                    "classifier_confidence": prediction["confidence"],
                    "classifier_scores": prediction["scores"],
                    "token_usage": {},
                },
            }

        paper = chunks_by_paper.get(int(question["paper_id"]))
        if not paper:
            answer_text = "논문 본문 근거가 부족합니다."
            abstained = True
            return {
                "benchmark_question_id": int(question["id"]),
                "paper_id": int(question["paper_id"]),
                "category": question.get("category"),
                "predicted_category": predicted_category,
                "expected_answerable": bool(question.get("expected_answerable")),
                "status": "failed",
                "question_text": question.get("question_text"),
                "answer_text": answer_text,
                "citation_count": 0,
                "used_chunks": 0,
                "latency_ms": 0,
                "metrics": {"abstained": abstained, "grounded_pass": False, "answer_mode": "missing_chunks", "token_usage": {}},
            }

        query_vector = np.asarray(query_embeddings[int(question["id"])], dtype=np.float32)
        scores = cosine_scores(query_vector, paper["matrix"])
        top_k = TOP_K_BY_CLASS.get(predicted_category, 6)
        top_indices = np.argsort(scores)[::-1][:top_k]
        hits = []
        for rank, idx in enumerate(top_indices, start=1):
            row = dict(paper["rows"][int(idx)])
            row["score"] = float(scores[int(idx)])
            row["rank"] = rank
            hits.append(row)

        context = build_context(hits, CONTEXT_CHARS_BY_CLASS.get(predicted_category, 900))
        messages = make_messages(predicted_category, str(question.get("question_text") or ""), context)
        async with semaphore:
            started = time.perf_counter()
            try:
                answer_text, token_usage = await call_response(
                    async_client,
                    model=model,
                    messages=messages,
                    max_output_tokens=int(args.max_output_tokens),
                )
                answer_mode = "openai"
            except Exception as exc:  # noqa: BLE001
                answer_text = f"ERROR: {type(exc).__name__}: {exc}"
                token_usage = {}
                answer_mode = "error"
            latency_ms = int((time.perf_counter() - started) * 1000)

        abstained = is_abstention(answer_text)
        c_count = citation_count(answer_text)
        used_chunks = len(hits) if hits else 0
        expect_answer = bool(question.get("expected_answerable"))
        if expect_answer:
            passed = (not abstained) and c_count > 0 and used_chunks > 0
            grounded_pass = c_count > 0 and not abstained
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
            "citation_count": c_count,
            "used_chunks": used_chunks,
            "latency_ms": latency_ms,
            "metrics": {
                "abstained": abstained,
                "grounded_pass": grounded_pass,
                "answer_mode": answer_mode,
                "hit_count": len(hits),
                "routed_top_k": top_k,
                "top1_score": hits[0]["score"] if hits else None,
                "classifier_confidence": prediction["confidence"],
                "classifier_scores": prediction["scores"],
                "token_usage": token_usage,
            },
        }

    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    tasks = [asyncio.create_task(evaluate_question(question, semaphore)) for question in questions]
    items: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for idx, task in enumerate(asyncio.as_completed(tasks), start=1):
        items.append(await task)
        if idx % 50 == 0 or idx == len(tasks):
            print(f"{model}: {idx}/{len(tasks)} done ({time.perf_counter() - started_all:.1f}s)")

    experiment = build_summary(items)
    experiment["wall_time_seconds"] = round(time.perf_counter() - started_all, 1)
    payload = {
        "policy_name": f"exp15_cost_latency_{model.replace('.', '_').replace('-', '_')}",
        "model": model,
        "router_source": "EXP7 classifier predictions reused",
        "answer_top_k_by_class": TOP_K_BY_CLASS,
        "context_chars_by_class": CONTEXT_CHARS_BY_CLASS,
        "max_output_tokens": int(args.max_output_tokens),
        "experiment": experiment,
        "estimated_cost_usd": estimated_cost(model, experiment["token_usage"]),
    }
    return {"payload": payload, "items": items}


async def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required.")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    db_path = runtime_db_path()
    print(f"DB: {db_path}")
    questions = read_questions(db_path)
    predictions_all = json.loads(EXP7_CLASSIFIER_PREDICTIONS_PATH.read_text(encoding="utf-8"))
    predictions_by_qid = {int(item["benchmark_question_id"]): item for item in predictions_all}
    questions = [q for q in questions if int(q["id"]) in predictions_by_qid]
    if not questions:
        raise SystemExit("No benchmark questions matched EXP7 classifier predictions.")
    print(f"questions: {len(questions)}")

    chunks_by_paper = load_chunks(db_path, args.backend_key)
    print(f"papers with chunks: {len(chunks_by_paper)}")
    sync_client = OpenAI()
    query_embeddings = embed_questions(sync_client, questions, args.embedding_model)

    exp13_payload = json.loads(EXP13_SUMMARY_PATH.read_text(encoding="utf-8"))
    exp13_summary = dict(exp13_payload["experiment"])
    if "weighted_score" not in exp13_summary:
        exp13_summary["weighted_score"] = round(
            100
            * (
                0.3 * float(exp13_summary["summary_quality"])
                + 0.3 * float(exp13_summary["application_quality"])
                + 0.4 * float(exp13_summary["hallucination_free"])
            ),
            2,
        )
    compare = {"exp13": exp13_summary}

    comparison_rows = []
    for model in args.models:
        result = await run_model(args, model, {
            "questions": questions,
            "predictions_by_qid": predictions_by_qid,
            "query_embeddings": query_embeddings,
            "chunks_by_paper": chunks_by_paper,
        })
        suffix = model.replace(".", "_").replace("-", "_")
        prefix = f"{args.output_prefix}-{suffix}" + (f"-limit{args.limit}" if args.limit else "")
        items_path = REPORTS_DIR / f"{prefix}-items.json"
        summary_path = REPORTS_DIR / f"{prefix}-summary.json"
        md_path = REPORTS_DIR / f"{prefix}-summary.md"
        items_path.write_text(json.dumps(result["items"], ensure_ascii=False, indent=2), encoding="utf-8")
        result["payload"]["items_path"] = f"reports/{items_path.name}"
        summary_path.write_text(json.dumps(result["payload"], ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(build_markdown(result["payload"], compare), encoding="utf-8")
        exp = result["payload"]["experiment"]
        comparison_rows.append(
            {
                "model": model,
                "weighted_score": exp["weighted_score"],
                "summary_quality": exp["summary_quality"],
                "application_quality": exp["application_quality"],
                "hallucination_free": exp["hallucination_free"],
                "avg_latency_ms": exp["avg_latency_ms"],
                "avg_latency_including_skips_ms": exp["avg_latency_including_skips_ms"],
                "total_tokens": exp["token_usage"]["total_tokens_total"],
                "prompt_tokens": exp["token_usage"]["prompt_tokens_total"],
                "completion_tokens": exp["token_usage"]["completion_tokens_total"],
                "estimated_cost_usd": result["payload"]["estimated_cost_usd"],
                "summary_path": f"reports/{summary_path.name}",
            }
        )
        print(json.dumps(comparison_rows[-1], ensure_ascii=False, indent=2))

    comparison_path = REPORTS_DIR / f"{args.output_prefix}-comparison" + (f"-limit{args.limit}" if args.limit else "") + ".json"
    comparison_path.write_text(
        json.dumps({"exp13": exp13_summary, "exp15": comparison_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"comparison: {comparison_path}")


if __name__ == "__main__":
    asyncio.run(main())
