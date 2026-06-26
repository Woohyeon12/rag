from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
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

import nest_asyncio
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
try:
    from ragas.metrics.collections import Faithfulness, ResponseRelevancy
    from ragas.metrics import LLMContextPrecisionWithoutReference
except ImportError:
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy
from ragas.run_config import RunConfig

from app.config import Settings
from app.services.helpers import normalize_space
from app.services.rag import search_relevant_chunks


REPORTS_DIR = PROJECT_ROOT / "reports"
CATEGORY_LABELS = {
    "summary_core": "summary",
    "industry_application": "application",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items-path", default=str(REPORTS_DIR / "exp7-router-items.json"))
    parser.add_argument("--output-prefix", default="ragas-exp7-s100-a100")
    parser.add_argument("--summary-n", type=int, default=100)
    parser.add_argument("--application-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--context-max-chars", type=int, default=1400)
    parser.add_argument("--retrieval-concurrency", type=int, default=8)
    parser.add_argument("--judge-model", default="gpt-4.1-mini")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--ragas-workers", type=int, default=8)
    parser.add_argument("--ragas-batch-size", type=int, default=20)
    return parser.parse_args()


def _load_items(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_by_category(items: list[dict[str, Any]], category: str, n: int, seed: int) -> list[dict[str, Any]]:
    rows = [item for item in items if str(item.get("category") or "") == category]
    rows.sort(key=lambda item: int(item.get("benchmark_question_id") or 0))
    if len(rows) < n:
        raise ValueError(f"{category} has only {len(rows)} rows, but {n} requested.")
    rng = random.Random(seed + sum(ord(ch) for ch in category))
    return rng.sample(rows, n)


def _clean_context(text: str, max_chars: int) -> str:
    cleaned = normalize_space(text)
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip()
    return cleaned


async def _attach_contexts(
    settings: Settings,
    sampled_items: list[dict[str, Any]],
    *,
    top_k: int,
    context_max_chars: int,
    concurrency: int,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def build_row(item: dict[str, Any]) -> dict[str, Any]:
        question = normalize_space(str(item.get("question_text") or ""))
        async with semaphore:
            hits = await search_relevant_chunks(
                settings,
                question,
                paper_id=int(item["paper_id"]),
                source="all",
                days=None,
                top_k=top_k,
            )
        contexts = [
            _clean_context(str(hit.get("chunk_text") or ""), context_max_chars)
            for hit in hits
            if normalize_space(str(hit.get("chunk_text") or ""))
        ]
        metrics = dict(item.get("metrics") or {})
        return {
            "benchmark_question_id": int(item.get("benchmark_question_id") or 0),
            "paper_id": int(item.get("paper_id") or 0),
            "category": str(item.get("category") or ""),
            "category_label": CATEGORY_LABELS.get(str(item.get("category") or ""), str(item.get("category") or "")),
            "predicted_category": str(item.get("predicted_category") or ""),
            "status": str(item.get("status") or ""),
            "answer_mode": str(metrics.get("answer_mode") or ""),
            "abstained": bool(metrics.get("abstained")),
            "question": question,
            "answer": normalize_space(str(item.get("answer_text") or "")),
            "retrieved_contexts": contexts,
            "retrieved_context_count": len(contexts),
            "retrieved_context_chars": sum(len(context) for context in contexts),
            "original_latency_ms": int(item.get("latency_ms") or 0),
            "original_used_chunks": int(item.get("used_chunks") or 0),
            "original_citation_count": int(item.get("citation_count") or 0),
        }

    return [await task for task in asyncio.as_completed([asyncio.create_task(build_row(item)) for item in sampled_items])]


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _summarize(rows: list[dict[str, Any]], metric_names: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total": len(rows),
        "status_pass_rate": round(sum(1 for row in rows if row.get("status") == "passed") / len(rows), 4)
        if rows
        else None,
        "abstention_rate": round(sum(1 for row in rows if row.get("abstained")) / len(rows), 4) if rows else None,
        "avg_retrieved_context_count": round(mean(row["retrieved_context_count"] for row in rows), 2) if rows else None,
        "avg_retrieved_context_chars": round(mean(row["retrieved_context_chars"] for row in rows), 1) if rows else None,
    }
    for metric in metric_names:
        values = [_safe_float(row.get(metric)) for row in rows]
        clean_values = [value for value in values if value is not None]
        summary[metric] = {
            "mean": round(mean(clean_values), 4) if clean_values else None,
            "valid_count": len(clean_values),
            "null_count": len(rows) - len(clean_values),
        }
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]], metric_names: list[str]) -> None:
    import csv

    fieldnames = [
        "benchmark_question_id",
        "paper_id",
        "category",
        "predicted_category",
        "status",
        "answer_mode",
        "abstained",
        "retrieved_context_count",
        "retrieved_context_chars",
        "original_latency_ms",
        "original_used_chunks",
        "original_citation_count",
        *metric_names,
        "question",
        "answer",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["category"], item["benchmark_question_id"])):
            writer.writerow({key: row.get(key) for key in fieldnames})


def _build_markdown(payload: dict[str, Any]) -> str:
    metric_names = payload["metric_names"]
    lines = [
        "# RAGAS Sample Evaluation",
        "",
        f"- Source items: `{payload['items_path']}`",
        f"- Sample: summary `{payload['sample_counts']['summary_core']}`, application `{payload['sample_counts']['industry_application']}`",
        f"- Judge model: `{payload['judge_model']}`",
        f"- Embedding model: `{payload['embedding_model']}`",
        f"- Retrieval top-k: `{payload['top_k']}`",
        f"- Context max chars per chunk: `{payload['context_max_chars']}`",
        "- Metrics: faithfulness, answer relevancy, LLM context precision without reference",
        "",
        "## Category Summary",
        "",
        "| Category | Status pass | Abstention | Faithfulness | Answer relevancy | Context precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    metric_columns = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "Answer relevancy",
        "llm_context_precision_without_reference": "Context precision",
    }
    for category in ["summary_core", "industry_application", "overall"]:
        item = payload["summary"][category]
        label = "overall" if category == "overall" else CATEGORY_LABELS[category]
        values = []
        for metric in metric_names:
            value = item[metric]["mean"]
            values.append("NULL" if value is None else f"{value:.4f}")
        lines.append(
            f"| {label} | {item['status_pass_rate']:.4f} | {item['abstention_rate']:.4f} | "
            f"{values[0]} | {values[1]} | {values[2]} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Related/irrelevant questions are excluded; hall-free is already evaluated separately.",
            "- No gold reference answers were available, so reference-dependent RAGAS metrics were not used.",
            "- Existing EXP answers were reused. Only retrieval contexts were reconstructed for RAGAS.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    settings = Settings()
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is required for RAGAS evaluation.")

    items_path = Path(args.items_path)
    items = _load_items(items_path)
    sampled = [
        *_sample_by_category(items, "summary_core", int(args.summary_n), int(args.seed)),
        *_sample_by_category(items, "industry_application", int(args.application_n), int(args.seed)),
    ]

    contextual_rows = asyncio.run(
        _attach_contexts(
            settings,
            sampled,
            top_k=int(args.top_k),
            context_max_chars=int(args.context_max_chars),
            concurrency=int(args.retrieval_concurrency),
        )
    )
    dataset = Dataset.from_list(
        [
            {
                "user_input": row["question"],
                "response": row["answer"],
                "retrieved_contexts": row["retrieved_contexts"],
            }
            for row in contextual_rows
        ]
    )

    nest_asyncio.apply()
    llm = LangchainLLMWrapper(ChatOpenAI(model=str(args.judge_model), temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=str(args.embedding_model)))
    metrics = [
        Faithfulness(llm=llm),
        ResponseRelevancy(llm=llm, embeddings=embeddings, strictness=1),
        LLMContextPrecisionWithoutReference(llm=llm),
    ]
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=240, max_retries=3, max_workers=int(args.ragas_workers), seed=int(args.seed)),
        batch_size=int(args.ragas_batch_size),
        raise_exceptions=False,
        show_progress=True,
    )
    result_df = result.to_pandas()
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "llm_context_precision_without_reference",
    ]
    scored_rows: list[dict[str, Any]] = []
    for index, row in enumerate(contextual_rows):
        scored = dict(row)
        for metric in metric_names:
            scored[metric] = _safe_float(result_df.iloc[index].get(metric))
        scored_rows.append(scored)

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        by_category[row["category"]].append(row)

    summary = {
        "summary_core": _summarize(by_category["summary_core"], metric_names),
        "industry_application": _summarize(by_category["industry_application"], metric_names),
        "overall": _summarize(scored_rows, metric_names),
    }
    payload = {
        "items_path": str(items_path),
        "judge_model": str(args.judge_model),
        "embedding_model": str(args.embedding_model),
        "top_k": int(args.top_k),
        "context_max_chars": int(args.context_max_chars),
        "sample_counts": {
            "summary_core": int(args.summary_n),
            "industry_application": int(args.application_n),
        },
        "seed": int(args.seed),
        "metric_names": metric_names,
        "summary": summary,
        "rows": scored_rows,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / f"{args.output_prefix}.json"
    csv_path = REPORTS_DIR / f"{args.output_prefix}.csv"
    md_path = REPORTS_DIR / f"{args.output_prefix}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(csv_path, scored_rows, metric_names)
    md_path.write_text(_build_markdown(payload), encoding="utf-8")

    print(json.dumps({"json_path": str(json_path), "csv_path": str(csv_path), "md_path": str(md_path), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
