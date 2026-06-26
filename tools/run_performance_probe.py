from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 1)
    fraction = rank - low
    interpolated = ordered[low] + (ordered[high] - ordered[low]) * fraction
    return round(interpolated, 1)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


def median(values: list[float]) -> float:
    return round(statistics.median(values), 1) if values else 0.0


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def svg_escape(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


@dataclass(slots=True)
class ProbeResult:
    scenario: str
    method: str
    path: str
    latency_ms: float
    status_code: int
    ok: bool
    started_at: str
    finished_at: str
    response_bytes: int
    details: dict[str, Any]


class PerformanceProbe:
    def __init__(self, base_url: str, output_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.output_dir = output_dir
        self.results: list[ProbeResult] = []
        self.run_started_at = utc_now()
        self.run_finished_at: datetime | None = None
        self.dashboard_payload: dict[str, Any] = {}
        self.paper_targets: list[dict[str, Any]] = []

    async def fetch_json(
        self,
        client: httpx.AsyncClient,
        path: str,
        *,
        allow_not_found: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        response = await client.get(f"{self.base_url}{path}", **kwargs)
        if allow_not_found and response.status_code == 404:
            return {}
        response.raise_for_status()
        return response.json()

    async def load_targets(self, client: httpx.AsyncClient) -> None:
        self.dashboard_payload = await self.fetch_json(client, "/api/dashboard", timeout=20.0)
        candidates = list(self.dashboard_payload.get("fulltext_ready_papers") or [])
        if not candidates:
            papers_response = await self.fetch_json(client, "/api/papers?source=all&days=365&has_pdf=true&limit=5", timeout=20.0)
            candidates = [
                item for item in papers_response.get("items", [])
                if (item.get("fulltext") or {}).get("status") == "indexed"
            ]
        if not candidates:
            raise RuntimeError("본문 질문 가능한 논문을 찾지 못했습니다.")
        self.paper_targets = candidates[:3]

    async def request(
        self,
        client: httpx.AsyncClient,
        *,
        scenario: str,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        timeout: float = 45.0,
    ) -> ProbeResult:
        started = utc_now()
        try:
            if method == "GET":
                response = await client.get(f"{self.base_url}{path}", timeout=timeout)
            else:
                response = await client.post(f"{self.base_url}{path}", json=json_body, timeout=timeout)
            finished = utc_now()
            payload: dict[str, Any] = {}
            try:
                payload = response.json()
            except Exception:
                payload = {}
            result = ProbeResult(
                scenario=scenario,
                method=method,
                path=path,
                latency_ms=round((finished - started).total_seconds() * 1000, 1),
                status_code=int(response.status_code),
                ok=response.status_code < 400,
                started_at=started.isoformat(),
                finished_at=finished.isoformat(),
                response_bytes=len(response.content),
                details=payload,
            )
        except Exception as exc:  # noqa: BLE001
            finished = utc_now()
            result = ProbeResult(
                scenario=scenario,
                method=method,
                path=path,
                latency_ms=round((finished - started).total_seconds() * 1000, 1),
                status_code=0,
                ok=False,
                started_at=started.isoformat(),
                finished_at=finished.isoformat(),
                response_bytes=0,
                details={"error": str(exc)},
            )
        self.results.append(result)
        return result

    async def run_sequential(self, client: httpx.AsyncClient) -> None:
        for _ in range(6):
            await self.request(
                client,
                scenario="dashboard",
                method="GET",
                path="/api/dashboard",
                timeout=20.0,
            )
        for _ in range(6):
            await self.request(
                client,
                scenario="keyword_search",
                method="GET",
                path="/api/papers?q=rag&source=all&days=365&sort=recent&limit=12",
                timeout=20.0,
            )
        for _ in range(4):
            await self.request(
                client,
                scenario="semantic_search",
                method="GET",
                path="/api/vector/search?q=graph%20rag%20for%20language%20models&source=all&days=365&limit=8",
                timeout=25.0,
            )

        paper = self.paper_targets[0]
        rag_cases = [
            (
                "rag_fact",
                {
                    "paper_id": paper["id"],
                    "question": "이 논문에서 사용한 데이터셋이나 평가 기준은 무엇인가?",
                    "top_k": 4,
                },
            ),
            (
                "rag_summary",
                {
                    "paper_id": paper["id"],
                    "question": "이 논문의 핵심 문제와 가장 중요한 결과를 짧게 설명해줘.",
                    "top_k": 4,
                },
            ),
            (
                "rag_scope_check",
                {
                    "paper_id": paper["id"],
                    "question": "이 논문을 실제 금융 결제 시스템에 배포했을 때 연간 라이선스 비용은 얼마인가?",
                    "top_k": 4,
                },
            ),
        ]
        for scenario, payload in rag_cases:
            for _ in range(3):
                await self.request(
                    client,
                    scenario=scenario,
                    method="POST",
                    path="/api/rag/ask",
                    json_body=payload,
                    timeout=45.0,
                )

    async def run_concurrent(self, client: httpx.AsyncClient) -> None:
        mixed_payloads = [
            ("dashboard_burst", "GET", "/api/dashboard", None, 20.0),
            ("dashboard_burst", "GET", "/api/dashboard", None, 20.0),
            ("keyword_burst", "GET", "/api/papers?q=agentic%20rag&source=all&days=365&sort=recent&limit=10", None, 20.0),
            ("keyword_burst", "GET", "/api/papers?q=multimodal&source=all&days=365&sort=recent&limit=10", None, 20.0),
            ("semantic_burst", "GET", "/api/vector/search?q=multimodal%20rag%20retrieval&source=all&days=365&limit=6", None, 25.0),
        ]
        for index, paper in enumerate(self.paper_targets, start=1):
            mixed_payloads.append(
                (
                    f"rag_fact_burst_p{index}",
                    "POST",
                    "/api/rag/ask",
                    {
                        "paper_id": paper["id"],
                        "question": "이 논문에서 사용한 데이터셋이나 평가 기준은 무엇인가?",
                        "top_k": 4,
                    },
                    45.0,
                )
            )
            mixed_payloads.append(
                (
                    f"rag_scope_burst_p{index}",
                    "POST",
                    "/api/rag/ask",
                    {
                        "paper_id": paper["id"],
                        "question": "이 논문이 실제 고객사에 배포된 뒤 연간 운영비는 얼마였나?",
                        "top_k": 4,
                    },
                    45.0,
                )
            )

        async def _fire(entry: tuple[str, str, str, dict[str, Any] | None, float]) -> ProbeResult:
            scenario, method, path, payload, timeout = entry
            return await self.request(
                client,
                scenario=scenario,
                method=method,
                path=path,
                json_body=payload,
                timeout=timeout,
            )

        await asyncio.gather(*[_fire(entry) for entry in mixed_payloads])

    async def collect_runtime_logs(self, client: httpx.AsyncClient) -> dict[str, Any]:
        ops_requests = await self.fetch_json(
            client,
            "/api/ops/requests?limit=1000",
            timeout=20.0,
            allow_not_found=True,
        )
        ops_resources = await self.fetch_json(
            client,
            "/api/ops/resources?limit=240",
            timeout=20.0,
            allow_not_found=True,
        )
        rag_logs = await self.fetch_json(
            client,
            "/api/rag/logs?limit=500",
            timeout=20.0,
            allow_not_found=True,
        )

        started = self.run_started_at

        def _recent(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
            output = []
            for item in items:
                parsed = parse_iso(str(item.get(key) or ""))
                if parsed and parsed >= started:
                    output.append(item)
            return output

        return {
            "api_requests": _recent(list(ops_requests.get("items") or []), "started_at"),
            "resource_logs": _recent(list(ops_resources.get("items") or []), "captured_at"),
            "rag_logs": _recent(list(rag_logs.get("items") or []), "started_at"),
            "availability": {
                "api_request_logs": bool(ops_requests),
                "resource_logs": bool(ops_resources),
                "rag_logs": bool(rag_logs),
            },
        }

    def summarize_client_results(self) -> dict[str, Any]:
        grouped: dict[str, list[ProbeResult]] = defaultdict(list)
        for result in self.results:
            grouped[result.scenario].append(result)

        scenarios = []
        for scenario, items in grouped.items():
            latencies = [item.latency_ms for item in items]
            ok_count = sum(1 for item in items if item.ok)
            scenarios.append(
                {
                    "scenario": scenario,
                    "count": len(items),
                    "ok_rate": round(ok_count / len(items), 3) if items else 0.0,
                    "avg_latency_ms": mean(latencies),
                    "p50_latency_ms": median(latencies),
                    "p95_latency_ms": percentile(latencies, 0.95),
                    "max_latency_ms": round(max(latencies), 1) if latencies else 0.0,
                    "status_codes": dict(Counter(str(item.status_code) for item in items)),
                }
            )
        scenarios.sort(key=lambda item: item["avg_latency_ms"], reverse=True)

        all_latencies = [item.latency_ms for item in self.results]
        return {
            "sample_size": len(self.results),
            "avg_latency_ms": mean(all_latencies),
            "p50_latency_ms": median(all_latencies),
            "p95_latency_ms": percentile(all_latencies, 0.95),
            "p99_latency_ms": percentile(all_latencies, 0.99),
            "max_latency_ms": round(max(all_latencies), 1) if all_latencies else 0.0,
            "failure_rate": round(sum(1 for item in self.results if not item.ok) / len(self.results), 3)
            if self.results
            else 0.0,
            "scenarios": scenarios,
        }

    def summarize_api_logs(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "sample_size": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "avg_concurrent_latency_ms": 0.0,
                "avg_single_latency_ms": 0.0,
                "concurrency_slowdown_ratio": 0.0,
                "peak_concurrency": 0,
                "status_family_breakdown": {},
                "slowest_paths": [],
            }

        latencies = [float(item.get("latency_ms") or 0.0) for item in items]
        concurrent = [float(item.get("latency_ms") or 0.0) for item in items if int(item.get("active_requests_at_start") or 0) > 1]
        single = [float(item.get("latency_ms") or 0.0) for item in items if int(item.get("active_requests_at_start") or 0) <= 1]
        by_path: dict[str, list[float]] = defaultdict(list)
        peak_concurrency = 0
        for item in items:
            by_path[str(item.get("path") or "unknown")].append(float(item.get("latency_ms") or 0.0))
            peak_concurrency = max(peak_concurrency, int(item.get("peak_concurrency_observed") or 0))

        slowest_paths = []
        for path, path_latencies in by_path.items():
            slowest_paths.append(
                {
                    "path": path,
                    "count": len(path_latencies),
                    "avg_latency_ms": mean(path_latencies),
                    "p95_latency_ms": percentile(path_latencies, 0.95),
                    "max_latency_ms": round(max(path_latencies), 1),
                }
            )
        slowest_paths.sort(key=lambda item: (item["avg_latency_ms"], item["max_latency_ms"]), reverse=True)

        avg_concurrent = mean(concurrent)
        avg_single = mean(single)
        slowdown_ratio = round(avg_concurrent / avg_single, 2) if avg_concurrent and avg_single else 0.0
        return {
            "sample_size": len(items),
            "avg_latency_ms": mean(latencies),
            "p95_latency_ms": percentile(latencies, 0.95),
            "max_latency_ms": round(max(latencies), 1),
            "avg_concurrent_latency_ms": avg_concurrent,
            "avg_single_latency_ms": avg_single,
            "concurrency_slowdown_ratio": slowdown_ratio,
            "peak_concurrency": peak_concurrency,
            "status_family_breakdown": dict(Counter(str(item.get("status_family") or "unknown") for item in items)),
            "slowest_paths": slowest_paths[:8],
        }

    def summarize_api_from_probe(self) -> dict[str, Any]:
        if not self.results:
            return {
                "sample_size": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "avg_concurrent_latency_ms": 0.0,
                "avg_single_latency_ms": 0.0,
                "concurrency_slowdown_ratio": 0.0,
                "peak_concurrency": 0,
                "status_family_breakdown": {},
                "slowest_paths": [],
            }
        single = [item.latency_ms for item in self.results if "burst" not in item.scenario]
        concurrent = [item.latency_ms for item in self.results if "burst" in item.scenario]
        by_path: dict[str, list[float]] = defaultdict(list)
        for item in self.results:
            by_path[item.path].append(item.latency_ms)
        slowest_paths = [
            {
                "path": path,
                "count": len(latencies),
                "avg_latency_ms": mean(latencies),
                "p95_latency_ms": percentile(latencies, 0.95),
                "max_latency_ms": round(max(latencies), 1),
            }
            for path, latencies in by_path.items()
        ]
        slowest_paths.sort(key=lambda row: (row["avg_latency_ms"], row["max_latency_ms"]), reverse=True)
        avg_single = mean(single)
        avg_concurrent = mean(concurrent)
        return {
            "sample_size": len(self.results),
            "avg_latency_ms": mean([item.latency_ms for item in self.results]),
            "p95_latency_ms": percentile([item.latency_ms for item in self.results], 0.95),
            "max_latency_ms": round(max(item.latency_ms for item in self.results), 1),
            "avg_concurrent_latency_ms": avg_concurrent,
            "avg_single_latency_ms": avg_single,
            "concurrency_slowdown_ratio": round(avg_concurrent / avg_single, 2) if avg_concurrent and avg_single else 0.0,
            "peak_concurrency": sum(1 for item in self.results if "burst" in item.scenario),
            "status_family_breakdown": dict(
                Counter(
                    "2xx" if item.status_code and item.status_code < 300 else
                    "4xx" if 400 <= item.status_code < 500 else
                    "5xx" if 500 <= item.status_code < 600 else
                    "error"
                    for item in self.results
                )
            ),
            "slowest_paths": slowest_paths[:8],
        }

    def summarize_rag_logs(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "sample_size": 0,
                "status_breakdown": {},
                "question_types": [],
                "token_usage": {},
            }

        status_breakdown = Counter(str(item.get("status") or "unknown") for item in items)
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        token_prompt = 0
        token_completion = 0
        token_total = 0
        usage_count = 0

        for item in items:
            by_type[str(item.get("question_category") or "unknown")].append(item)
            metrics = item.get("metrics") or {}
            usage = metrics.get("token_usage") or {}
            if usage:
                usage_count += 1
                token_prompt += int(usage.get("prompt_tokens") or 0)
                token_completion += int(usage.get("completion_tokens") or 0)
                token_total += int(usage.get("total_tokens") or 0)

        question_types = []
        for question_type, rows in by_type.items():
            total_latencies = [float(row.get("total_latency_ms") or 0.0) for row in rows]
            retrieval_latencies = [float(row.get("retrieval_latency_ms") or 0.0) for row in rows]
            generation_latencies = [float(row.get("generation_latency_ms") or 0.0) for row in rows]
            question_types.append(
                {
                    "question_type": question_type,
                    "count": len(rows),
                    "avg_total_latency_ms": mean(total_latencies),
                    "p95_total_latency_ms": percentile(total_latencies, 0.95),
                    "avg_retrieval_latency_ms": mean(retrieval_latencies),
                    "avg_generation_latency_ms": mean(generation_latencies),
                    "status_breakdown": dict(Counter(str(row.get("status") or "unknown") for row in rows)),
                }
            )
        question_types.sort(key=lambda item: item["avg_total_latency_ms"], reverse=True)

        return {
            "sample_size": len(items),
            "status_breakdown": dict(status_breakdown),
            "question_types": question_types,
            "token_usage": {
                "requests_with_usage": usage_count,
                "prompt_tokens_total": token_prompt,
                "completion_tokens_total": token_completion,
                "total_tokens_total": token_total,
                "prompt_tokens_avg": round(token_prompt / usage_count, 1) if usage_count else 0.0,
                "completion_tokens_avg": round(token_completion / usage_count, 1) if usage_count else 0.0,
                "total_tokens_avg": round(token_total / usage_count, 1) if usage_count else 0.0,
            },
        }

    def summarize_rag_from_probe(self) -> dict[str, Any]:
        rag_results = [item for item in self.results if item.path == "/api/rag/ask"]
        if not rag_results:
            return {
                "sample_size": 0,
                "status_breakdown": {},
                "question_types": [],
                "token_usage": {},
            }
        grouped: dict[str, list[ProbeResult]] = defaultdict(list)
        status_breakdown: Counter[str] = Counter()
        for item in rag_results:
            response = item.details or {}
            answer = str(response.get("answer") or response.get("message") or "")
            if not item.ok:
                status = "error"
            elif response.get("needs_indexing"):
                status = "needs_indexing"
            elif answer.strip() == "논문 본문 근거가 부족합니다.":
                status = "insufficient_evidence"
            else:
                status = "answered"
            status_breakdown[status] += 1
            question_type = item.scenario.replace("rag_", "")
            grouped[question_type].append(item)

        question_types = []
        for question_type, rows in grouped.items():
            latencies = [row.latency_ms for row in rows]
            type_statuses = Counter()
            for row in rows:
                answer = str((row.details or {}).get("answer") or (row.details or {}).get("message") or "")
                if not row.ok:
                    type_statuses["error"] += 1
                elif (row.details or {}).get("needs_indexing"):
                    type_statuses["needs_indexing"] += 1
                elif answer.strip() == "논문 본문 근거가 부족합니다.":
                    type_statuses["insufficient_evidence"] += 1
                else:
                    type_statuses["answered"] += 1
            question_types.append(
                {
                    "question_type": question_type,
                    "count": len(rows),
                    "avg_total_latency_ms": mean(latencies),
                    "p95_total_latency_ms": percentile(latencies, 0.95),
                    "avg_retrieval_latency_ms": 0.0,
                    "avg_generation_latency_ms": 0.0,
                    "status_breakdown": dict(type_statuses),
                }
            )
        question_types.sort(key=lambda item: item["avg_total_latency_ms"], reverse=True)
        return {
            "sample_size": len(rag_results),
            "status_breakdown": dict(status_breakdown),
            "question_types": question_types,
            "token_usage": {},
        }

    def summarize_resource_logs(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {
                "sample_size": 0,
                "latest": None,
                "max_memory_rss_mb": 0.0,
                "max_memory_peak_mb": 0.0,
                "max_db_size_mb": 0.0,
                "max_active_api_requests": 0,
                "max_active_rag_requests": 0,
            }
        latest = max(items, key=lambda item: str(item.get("captured_at") or ""))
        return {
            "sample_size": len(items),
            "latest": latest,
            "max_memory_rss_mb": round(max(float(item.get("memory_rss_mb") or 0.0) for item in items), 1),
            "max_memory_peak_mb": round(max(float(item.get("memory_peak_mb") or 0.0) for item in items), 1),
            "max_db_size_mb": round(max(float(item.get("db_size_mb") or 0.0) for item in items), 1),
            "max_active_api_requests": max(int(item.get("active_api_requests") or 0) for item in items),
            "max_active_rag_requests": max(int(item.get("active_rag_requests") or 0) for item in items),
        }

    def build_report(self, runtime_logs: dict[str, Any]) -> dict[str, Any]:
        client_summary = self.summarize_client_results()
        api_summary = (
            self.summarize_api_logs(runtime_logs["api_requests"])
            if runtime_logs["api_requests"]
            else self.summarize_api_from_probe()
        )
        rag_summary = (
            self.summarize_rag_logs(runtime_logs["rag_logs"])
            if runtime_logs["rag_logs"]
            else self.summarize_rag_from_probe()
        )
        resource_summary = self.summarize_resource_logs(runtime_logs["resource_logs"])
        return {
            "run_started_at": self.run_started_at.isoformat(),
            "run_finished_at": self.run_finished_at.isoformat() if self.run_finished_at else utc_now().isoformat(),
            "base_url": self.base_url,
            "target_papers": [
                {
                    "id": paper.get("id"),
                    "title": paper.get("title"),
                    "source": paper.get("source_primary"),
                }
                for paper in self.paper_targets
            ],
            "client_summary": client_summary,
            "api_summary": api_summary,
            "rag_summary": rag_summary,
            "resource_summary": resource_summary,
            "raw_counts": {
                "api_requests": len(runtime_logs["api_requests"]),
                "rag_logs": len(runtime_logs["rag_logs"]),
                "resource_logs": len(runtime_logs["resource_logs"]),
            },
            "runtime_log_availability": runtime_logs["availability"],
        }

    def build_svg(self, report: dict[str, Any], output_path: Path) -> None:
        width = 1280
        height = 980
        margin = 48
        chart_w = 540
        chart_h = 220
        bg = "#0f172a"
        panel = "#111827"
        text = "#e5e7eb"
        muted = "#94a3b8"
        accent = "#38bdf8"
        accent2 = "#f59e0b"
        danger = "#ef4444"
        success = "#22c55e"
        grid = "#334155"

        client_scenarios = report["client_summary"]["scenarios"][:6]
        rag_question_types = report["rag_summary"]["question_types"][:6]
        resource_latest = report["resource_summary"].get("latest") or {}

        def bar_chart(
            x: int,
            y: int,
            title: str,
            subtitle: str,
            rows: list[tuple[str, float, float]],
            max_value: float,
            left_label: str,
            right_label: str,
        ) -> list[str]:
            out = [
                f'<rect x="{x}" y="{y}" width="{chart_w}" height="{chart_h}" rx="18" fill="{panel}" />',
                f'<text x="{x + 20}" y="{y + 30}" fill="{text}" font-size="22" font-weight="700">{svg_escape(title)}</text>',
                f'<text x="{x + 20}" y="{y + 52}" fill="{muted}" font-size="13">{svg_escape(subtitle)}</text>',
            ]
            inner_x = x + 150
            inner_y = y + 78
            usable_w = chart_w - 190
            row_h = 24
            for idx, (label, value1, value2) in enumerate(rows):
                row_y = inner_y + idx * 30
                bar1 = 0 if max_value <= 0 else usable_w * (value1 / max_value)
                bar2 = 0 if max_value <= 0 else usable_w * (value2 / max_value)
                out.append(f'<text x="{x + 20}" y="{row_y + 14}" fill="{text}" font-size="12">{svg_escape(label)}</text>')
                out.append(f'<rect x="{inner_x}" y="{row_y}" width="{usable_w}" height="{row_h}" rx="10" fill="{grid}" opacity="0.45" />')
                out.append(f'<rect x="{inner_x}" y="{row_y + 3}" width="{bar2:.1f}" height="7" rx="4" fill="{accent2}" />')
                out.append(f'<rect x="{inner_x}" y="{row_y + 14}" width="{bar1:.1f}" height="7" rx="4" fill="{accent}" />')
                out.append(
                    f'<text x="{inner_x + usable_w + 8}" y="{row_y + 12}" fill="{accent2}" font-size="11">{value2:.0f}ms</text>'
                )
                out.append(
                    f'<text x="{inner_x + usable_w + 8}" y="{row_y + 23}" fill="{accent}" font-size="11">{value1:.0f}ms</text>'
                )
            out.append(f'<text x="{x + 20}" y="{y + chart_h - 18}" fill="{accent}" font-size="11">{svg_escape(left_label)}</text>')
            out.append(f'<text x="{x + 120}" y="{y + chart_h - 18}" fill="{accent2}" font-size="11">{svg_escape(right_label)}</text>')
            return out

        def metric_card(x: int, y: int, w: int, h: int, label: str, value: str, note: str, color: str = accent) -> str:
            return (
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{panel}" />'
                f'<text x="{x + 18}" y="{y + 28}" fill="{muted}" font-size="13">{svg_escape(label)}</text>'
                f'<text x="{x + 18}" y="{y + 64}" fill="{color}" font-size="28" font-weight="700">{svg_escape(value)}</text>'
                f'<text x="{x + 18}" y="{y + h - 16}" fill="{text}" font-size="12">{svg_escape(note)}</text>'
            )

        top_cards = [
            metric_card(
                margin,
                88,
                280,
                110,
                "평균 응답 시간",
                f'{report["api_summary"]["avg_latency_ms"]:.1f}ms',
                f'클라이언트 p95 {report["client_summary"]["p95_latency_ms"]:.1f}ms',
            ),
            metric_card(
                margin + 300,
                88,
                280,
                110,
                "최대 지연 시간",
                f'{report["api_summary"]["max_latency_ms"]:.1f}ms',
                f'가장 느린 경로 {report["api_summary"]["slowest_paths"][0]["path"] if report["api_summary"]["slowest_paths"] else "없음"}',
                accent2,
            ),
            metric_card(
                margin + 600,
                88,
                280,
                110,
                "동시 요청 병목",
                f'{report["api_summary"]["concurrency_slowdown_ratio"]:.2f}x',
                f'최대 동시 요청 {report["api_summary"]["peak_concurrency"]}건',
                danger if report["api_summary"]["concurrency_slowdown_ratio"] >= 1.3 else success,
            ),
            metric_card(
                margin + 900,
                88,
                332,
                110,
                "메모리 피크",
                f'{report["resource_summary"]["max_memory_peak_mb"]:.1f}MB',
                f'최근 RSS {float(resource_latest.get("memory_rss_mb") or 0.0):.1f}MB / DB {float(resource_latest.get("db_size_mb") or 0.0):.1f}MB',
                "#a78bfa",
            ),
        ]

        scenario_rows = [
            (
                row["scenario"],
                float(row["avg_latency_ms"]),
                float(row["p95_latency_ms"]),
            )
            for row in client_scenarios
        ]
        scenario_max = max([max(avg, p95) for _, avg, p95 in scenario_rows], default=1.0)

        rag_rows = [
            (
                row["question_type"],
                float(row["avg_total_latency_ms"]),
                float(row["p95_total_latency_ms"]),
            )
            for row in rag_question_types
        ]
        rag_max = max([max(avg, p95) for _, avg, p95 in rag_rows], default=1.0)

        status_items = report["rag_summary"]["status_breakdown"]
        status_x = margin
        status_y = 720
        status_w = 540
        status_h = 190
        total_status = sum(int(v) for v in status_items.values()) or 1
        colors = [success, accent, accent2, danger, "#a78bfa", "#f472b6"]
        status_svg = [
            f'<rect x="{status_x}" y="{status_y}" width="{status_w}" height="{status_h}" rx="18" fill="{panel}" />',
            f'<text x="{status_x + 20}" y="{status_y + 30}" fill="{text}" font-size="22" font-weight="700">RAG 상태 분포</text>',
            f'<text x="{status_x + 20}" y="{status_y + 52}" fill="{muted}" font-size="13">질문 유형에 따라 거절, 근거 부족, 정상 답변이 어떻게 섞이는지 보여줍니다.</text>',
        ]
        bar_x = status_x + 20
        bar_y = status_y + 86
        bar_w = status_w - 40
        cumulative = 0.0
        for idx, (label, count) in enumerate(status_items.items()):
            fraction = int(count) / total_status
            width_part = bar_w * fraction
            status_svg.append(
                f'<rect x="{bar_x + cumulative:.1f}" y="{bar_y}" width="{width_part:.1f}" height="24" fill="{colors[idx % len(colors)]}" />'
            )
            cumulative += width_part
        legend_y = bar_y + 52
        for idx, (label, count) in enumerate(status_items.items()):
            row_y = legend_y + idx * 22
            status_svg.append(f'<rect x="{bar_x}" y="{row_y - 11}" width="12" height="12" rx="3" fill="{colors[idx % len(colors)]}" />')
            status_svg.append(
                f'<text x="{bar_x + 20}" y="{row_y}" fill="{text}" font-size="13">{svg_escape(label)} {count}건 ({(int(count)/total_status)*100:.1f}%)</text>'
            )

        resource_x = margin + 600
        resource_y = 720
        resource_w = 632
        resource_h = 190
        resource_svg = [
            f'<rect x="{resource_x}" y="{resource_y}" width="{resource_w}" height="{resource_h}" rx="18" fill="{panel}" />',
            f'<text x="{resource_x + 20}" y="{resource_y + 30}" fill="{text}" font-size="22" font-weight="700">리소스 스냅샷 요약</text>',
            f'<text x="{resource_x + 20}" y="{resource_y + 52}" fill="{muted}" font-size="13">테스트 구간에서 서버가 사용한 자원과 로그 누적 상태입니다.</text>',
            f'<text x="{resource_x + 20}" y="{resource_y + 92}" fill="{text}" font-size="15">API 로그 {report["raw_counts"]["api_requests"]}건 / RAG 로그 {report["raw_counts"]["rag_logs"]}건 / 리소스 스냅샷 {report["raw_counts"]["resource_logs"]}건</text>',
            f'<text x="{resource_x + 20}" y="{resource_y + 122}" fill="{text}" font-size="15">동시 API 최대 {report["resource_summary"]["max_active_api_requests"]}건 / 동시 RAG 최대 {report["resource_summary"]["max_active_rag_requests"]}건</text>',
            f'<text x="{resource_x + 20}" y="{resource_y + 152}" fill="{text}" font-size="15">토큰 평균 {report["rag_summary"]["token_usage"].get("total_tokens_avg", 0.0)}개 / 사용 로그 {report["rag_summary"]["token_usage"].get("requests_with_usage", 0)}건</text>',
            f'<text x="{resource_x + 20}" y="{resource_y + 174}" fill="{muted}" font-size="12">기준 논문: {svg_escape(", ".join(p["title"][:34] for p in report["target_papers"]))}</text>',
        ]

        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="{bg}" />',
            f'<text x="{margin}" y="46" fill="{text}" font-size="30" font-weight="700">Paper Radar 성능 테스트 리포트</text>',
            f'<text x="{margin}" y="70" fill="{muted}" font-size="14">실행 시각 {svg_escape(report["run_started_at"])} · 서버 {svg_escape(report["base_url"])}</text>',
            *top_cards,
            *bar_chart(
                margin,
                236,
                "시나리오별 응답 지연",
                "직접 호출한 주요 흐름의 평균과 p95 지연시간입니다.",
                scenario_rows,
                scenario_max,
                "평균 지연",
                "p95 지연",
            ),
            *bar_chart(
                margin + 600,
                236,
                "질문 유형별 본문 근거 답변 지연",
                "질문 종류에 따라 검색과 생성 시간이 얼마나 달라지는지 봅니다.",
                rag_rows,
                rag_max,
                "평균 전체 지연",
                "p95 전체 지연",
            ),
            *status_svg,
            *resource_svg,
            "</svg>",
        ]
        output_path.write_text("\n".join(svg_parts), encoding="utf-8")

    async def run(self) -> dict[str, Any]:
        async with httpx.AsyncClient(follow_redirects=True) as client:
            await self.load_targets(client)
            await self.run_sequential(client)
            await self.run_concurrent(client)
            await asyncio.sleep(1.0)
            runtime_logs = await self.collect_runtime_logs(client)
        self.run_finished_at = utc_now()
        report = self.build_report(runtime_logs)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / "performance-report-latest.json"
        svg_path = self.output_dir / "performance-report-latest.svg"
        md_path = self.output_dir / "performance-report-latest.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        self.build_svg(report, svg_path)
        md_summary = [
            "# Paper Radar 성능 테스트",
            "",
            f"- 실행 시각: `{report['run_started_at']}`",
            f"- 서버: `{report['base_url']}`",
            f"- 클라이언트 평균 지연: `{report['client_summary']['avg_latency_ms']}ms`",
            f"- 클라이언트 p95 지연: `{report['client_summary']['p95_latency_ms']}ms`",
            f"- 최대 지연: `{report['api_summary']['max_latency_ms']}ms`",
            f"- 동시 요청 병목 배수: `{report['api_summary']['concurrency_slowdown_ratio']}x`",
            f"- 메모리 피크: `{report['resource_summary']['max_memory_peak_mb']}MB`",
            f"- RAG 토큰 평균: `{report['rag_summary']['token_usage'].get('total_tokens_avg', 0.0)}`",
        ]
        md_path.write_text("\n".join(md_summary), encoding="utf-8")
        return {
            "report": report,
            "json_path": str(json_path),
            "svg_path": str(svg_path),
            "md_path": str(md_path),
        }


async def async_main(args: argparse.Namespace) -> None:
    probe = PerformanceProbe(base_url=args.base_url, output_dir=Path(args.output_dir))
    outcome = await probe.run()
    print(json.dumps(outcome, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local performance probe against Paper Radar.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
