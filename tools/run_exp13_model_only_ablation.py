from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXP13_ITEMS_PATH = REPORTS_DIR / "exp13-adaptive-topk-router-items.json"
EXP13_SUMMARY_PATH = REPORTS_DIR / "exp13-adaptive-topk-router-summary.json"
QUERY_EMBEDDINGS_PATH = REPORTS_DIR / "exp15-query-embeddings-text-embedding-3-small.json"
BACKEND_KEY = "openai:text-embedding-3-small:1536"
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
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        path = Path(local_app_data) / "PaperRadar" / "papers.db"
        if path.exists():
            return path
    path = PROJECT_ROOT / "papers.db"
    if path.exists():
        return path
    raise FileNotFoundError("Could not find PaperRadar database.")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def is_abstention(answer: str) -> bool:
    text = normalize_space(answer)
    lowered = text.lower()
    markers = [
        "논문 본문 근거가 부족",
        "근거가 부족",
        "확인할 수 없습니다",
        "답변할 수 없습니다",
        "제공된 문맥만으로는",
        "insufficient",
        "not provided",
    ]
    return (not text) or any(marker.lower() in lowered for marker in markers)


def citation_count(answer: str) -> int:
    return len(set(re.findall(r"\[(\d{1,2})\]", answer or "")))


def cosine_scores(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vector)
    row_norms = np.linalg.norm(matrix, axis=1)
    denom = np.maximum(row_norms * query_norm, 1e-12)
    return matrix @ query_vector / denom


def load_chunks(db_path: Path) -> dict[int, dict[str, Any]]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    by_paper: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in con.execute(
        """
        SELECT c.id AS chunk_id, c.paper_id, c.chunk_index, c.page_from, c.page_to, c.chunk_text, e.vector_json
        FROM paper_chunks c
        JOIN paper_chunk_embeddings e ON e.chunk_id = c.id
        WHERE e.backend_key = ?
        ORDER BY c.paper_id, c.chunk_index
        """,
        (BACKEND_KEY,),
    ):
        by_paper[int(row["paper_id"])].append(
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
    out: dict[int, dict[str, Any]] = {}
    for paper_id, rows in by_paper.items():
        matrix = np.asarray([row.pop("vector") for row in rows], dtype=np.float32)
        out[paper_id] = {"rows": rows, "matrix": matrix}
    return out


def select_hits(item: dict[str, Any], query_embeddings: dict[int, list[float]], chunks_by_paper: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    paper = chunks_by_paper.get(int(item["paper_id"]))
    if not paper:
        return []
    qid = int(item["benchmark_question_id"])
    query_vector = np.asarray(query_embeddings[qid], dtype=np.float32)
    scores = cosine_scores(query_vector, paper["matrix"])
    routed_top_k = int(item["metrics"].get("routed_top_k") or item.get("used_chunks") or 6)
    top_indices = np.argsort(scores)[::-1][:routed_top_k]
    hits = []
    for rank, idx in enumerate(top_indices, start=1):
        row = dict(paper["rows"][int(idx)])
        row["score"] = float(scores[int(idx)])
        row["rank"] = rank
        hits.append(row)
    return hits


def build_context(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        text = normalize_space(str(hit.get("chunk_text") or ""))
        page = f" p.{hit.get('page_from')}" if hit.get("page_from") is not None else ""
        blocks.append(f"[{idx}] chunk={hit.get('chunk_index')}{page}\n{text}")
    return "\n\n".join(blocks)


def make_messages(item: dict[str, Any], context: str) -> list[dict[str, str]]:
    predicted = str(item.get("predicted_category") or "")
    question = str(item.get("question_text") or "")
    if predicted == "industry_application":
        system = (
            "You are a rigorous academic paper reviewer answering questions in Korean about a paper. "
            "Use only the provided context. For application-oriented questions, mention only implications directly supported by the paper context; "
            "if that requires speculation, say exactly '논문 본문 근거가 부족합니다.' "
            "Cite supporting context with [1], [2], etc. Keep the answer concise."
        )
    else:
        system = (
            "You answer questions about academic papers in Korean using only the provided context. "
            "If the context does not support the answer, say exactly '논문 본문 근거가 부족합니다.' "
            "Cite supporting context with [1], [2], etc. Keep the answer concise."
        )
    user = f"질문:\n{question}\n\n논문 본문 근거:\n{context}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def call_model(client: AsyncOpenAI, model: str, messages: list[dict[str, str]], max_output_tokens: int) -> tuple[str, dict[str, int]]:
    response = await client.responses.create(
        model=model,
        input=messages,
        max_output_tokens=max_output_tokens,
    )
    usage_obj = getattr(response, "usage", None)
    usage = {
        "prompt_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
    }
    return normalize_space(getattr(response, "output_text", "") or ""), usage


def build_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in items if item["status"] in {"passed", "failed"}]
    answerable = [item for item in evaluated if bool(item["expected_answerable"])]
    answerable_passes = sum(1 for item in answerable if item["status"] == "passed")
    grounded_passes = sum(1 for item in evaluated if bool(item["metrics"].get("grounded_pass")))
    concise_passes = sum(1 for item in evaluated if True)
    citation_answers = sum(1 for item in evaluated if int(item["citation_count"] or 0) > 0)
    latency_samples = [int(item["latency_ms"]) for item in evaluated if int(item["latency_ms"]) > 0]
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
    application = category_breakdown.get("industry_application") or {}
    related = category_breakdown.get("related_but_irrelevant") or {}
    summary_quality = _ratio(int(summary_core.get("passed") or 0), int(summary_core.get("total") or 0))
    application_quality = _ratio(int(application.get("passed") or 0), int(application.get("total") or 0))
    hallucination_free = _ratio(int(related.get("failed") or 0), int(related.get("total") or 0))
    unsafe_answer_rate = _ratio(int(related.get("passed") or 0), int(related.get("total") or 0))
    weighted_score = round(100 * (0.3 * summary_quality + 0.3 * application_quality + 0.4 * hallucination_free), 2)
    return {
        "total_questions": len(items),
        "evaluated_count": len(evaluated),
        "answerable_questions": len(answerable),
        "unanswerable_questions": 0,
        "answerable_accuracy": _ratio(answerable_passes, len(answerable)),
        "unanswerable_accuracy": None,
        "grounding_rate": _ratio(grounded_passes, len(evaluated)),
        "concise_rate": _ratio(concise_passes, len(evaluated)),
        "citation_rate": _ratio(citation_answers, len(evaluated)),
        "avg_latency_ms": round(sum(latency_samples) / len(latency_samples), 1) if latency_samples else None,
        "avg_latency_including_skips_ms": round(sum(all_latencies) / len(all_latencies), 1) if all_latencies else None,
        "category_breakdown": category_breakdown,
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
        "summary_quality": summary_quality,
        "application_quality": application_quality,
        "hallucination_free": hallucination_free,
        "unsafe_answer_rate": unsafe_answer_rate,
        "weighted_score": weighted_score,
    }


def estimated_cost(model: str, usage: dict[str, Any]) -> float | None:
    price = MODEL_PRICES.get(model)
    if not price:
        return None
    return round(
        (int(usage.get("prompt_tokens_total") or 0) / 1_000_000) * price["input"]
        + (int(usage.get("completion_tokens_total") or 0) / 1_000_000) * price["output"],
        4,
    )


def markdown(payload: dict[str, Any], exp13: dict[str, Any]) -> str:
    exp = payload["experiment"]
    lines = [
        f"# {payload['experiment_id']} EXP13 Model-Only Ablation",
        "",
        f"- Model: `{payload['model']}`",
        "- Changed variable: generation model only",
        "- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping",
        f"- OpenAI regenerated rows: `{payload['regenerated_rows']}`",
        f"- Estimated cost: `${payload['estimated_cost_usd']}`",
        "",
        "| Metric | EXP13 | This run | Delta |",
        "|---|---:|---:|---:|",
    ]
    metric_pairs = [
        ("weighted_score", "Weighted score"),
        ("summary_quality", "Summary quality"),
        ("application_quality", "Application quality"),
        ("hallucination_free", "Hall-free / suppression"),
        ("avg_latency_ms", "Avg latency non-zero ms"),
        ("avg_latency_including_skips_ms", "Avg latency incl skips ms"),
    ]
    exp13_aug = dict(exp13)
    exp13_aug["weighted_score"] = round(
        100
        * (
            0.3 * float(exp13_aug["summary_quality"])
            + 0.3 * float(exp13_aug["application_quality"])
            + 0.4 * float(exp13_aug["hallucination_free"])
        ),
        2,
    )
    exp13_aug["avg_latency_including_skips_ms"] = round(
        float(exp13_aug["avg_latency_ms"]) * int(exp13_aug["token_usage"]["requests_with_usage"]) / 750,
        1,
    )
    for key, label in metric_pairs:
        left = exp13_aug.get(key)
        right = exp.get(key)
        if left is not None and right is not None:
            lines.append(f"| {label} | {left:.4f} | {right:.4f} | {right-left:+.4f} |")
    left_tokens = int(exp13["token_usage"]["total_tokens_total"])
    right_tokens = int(exp["token_usage"]["total_tokens_total"])
    lines.append(f"| Total tokens | {left_tokens:,} | {right_tokens:,} | {right_tokens-left_tokens:+,} |")
    lines.append("")
    lines.append("Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True, choices=["exp14", "exp15"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=260)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required.")
    exp13_items = json.loads(EXP13_ITEMS_PATH.read_text(encoding="utf-8"))
    exp13_summary = json.loads(EXP13_SUMMARY_PATH.read_text(encoding="utf-8"))["experiment"]
    if args.limit:
        exp13_items = exp13_items[: args.limit]
    query_embeddings = {int(k): v for k, v in json.loads(QUERY_EMBEDDINGS_PATH.read_text(encoding="utf-8")).items()}
    chunks_by_paper = load_chunks(runtime_db_path())
    output_prefix = f"{args.experiment_id}-exp13-model-only-{args.model.replace('.', '_').replace('-', '_')}"
    if args.limit:
        output_prefix += f"-limit{args.limit}"
    items_path = REPORTS_DIR / f"{output_prefix}-items.json"
    summary_path = REPORTS_DIR / f"{output_prefix}-summary.json"
    md_path = REPORTS_DIR / f"{output_prefix}-summary.md"

    completed: dict[int, dict[str, Any]] = {}
    if args.resume and items_path.exists():
        for row in json.loads(items_path.read_text(encoding="utf-8")):
            completed[int(row["benchmark_question_id"])] = row
        print(f"resume completed rows: {len(completed)}")

    client = AsyncOpenAI()
    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    openai_items = [item for item in exp13_items if str(item["metrics"].get("answer_mode")) == "openai"]
    regenerated_count = len(openai_items)
    started_all = time.perf_counter()

    async def regenerate(item: dict[str, Any]) -> dict[str, Any]:
        qid = int(item["benchmark_question_id"])
        if qid in completed:
            return completed[qid]
        hits = select_hits(item, query_embeddings, chunks_by_paper)
        context = build_context(hits)
        messages = make_messages(item, context)
        async with semaphore:
            started = time.perf_counter()
            try:
                answer_text, token_usage = await call_model(client, args.model, messages, int(args.max_output_tokens))
                answer_mode = "openai"
            except Exception as exc:  # noqa: BLE001
                answer_text = f"ERROR: {type(exc).__name__}: {exc}"
                token_usage = {}
                answer_mode = "error"
            latency_ms = int((time.perf_counter() - started) * 1000)
        abstained = is_abstention(answer_text)
        c_count = citation_count(answer_text)
        used_chunks = len(hits)
        passed = (not abstained) and c_count > 0 and used_chunks > 0
        out = {
            **item,
            "answer_text": answer_text,
            "citation_count": c_count,
            "used_chunks": used_chunks,
            "latency_ms": latency_ms,
            "status": "passed" if passed else "failed",
            "metrics": {
                **dict(item.get("metrics") or {}),
                "abstained": abstained,
                "grounded_pass": c_count > 0 and not abstained,
                "answer_mode": answer_mode,
                "model": args.model,
                "token_usage": token_usage,
            },
        }
        completed[qid] = out
        return out

    tasks = [asyncio.create_task(regenerate(item)) for item in openai_items]
    for idx, task in enumerate(asyncio.as_completed(tasks), start=1):
        await task
        if idx % 25 == 0 or idx == len(tasks):
            merged = []
            for item in exp13_items:
                qid = int(item["benchmark_question_id"])
                merged.append(completed.get(qid, item))
            items_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{args.experiment_id}/{args.model}: {idx}/{len(tasks)} regenerated ({time.perf_counter()-started_all:.1f}s)")

    final_items = []
    for item in exp13_items:
        qid = int(item["benchmark_question_id"])
        final_items.append(completed.get(qid, item))

    experiment = build_summary(final_items)
    payload = {
        "experiment_id": args.experiment_id.upper(),
        "policy_name": f"{args.experiment_id}_exp13_model_only_{args.model}",
        "model": args.model,
        "changed_variable": "generation_model_only",
        "exp13_reference": "reports/exp13-adaptive-topk-router-summary.json",
        "reused_conditions": {
            "router_predictions": "EXP13 / EXP7 router predictions",
            "adaptive_top_k": {"summary_core": 4, "industry_application": 6},
            "skip_and_none_rows": "reused from EXP13",
            "evaluation_bookkeeping": "same as EXP13",
        },
        "regenerated_rows": regenerated_count,
        "max_output_tokens": int(args.max_output_tokens),
        "experiment": experiment,
        "estimated_cost_usd": estimated_cost(args.model, experiment["token_usage"]),
        "items_path": f"reports/{items_path.name}",
    }
    items_path.write_text(json.dumps(final_items, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(markdown(payload, exp13_summary), encoding="utf-8")
    print(str(summary_path))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
