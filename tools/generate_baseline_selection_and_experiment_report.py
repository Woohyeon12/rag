from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
VIS_DIR = REPORTS_DIR / "visualizations"

RAG_TUNING_PATH = REPORTS_DIR / "rag-tuning" / "latest-rag-tuning.json"
TOPK_SAMPLE_PATH = REPORTS_DIR / "exp1-topk-sample-8-12-16.json"
EXP1_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
EXP2_PATH = REPORTS_DIR / "exp2-similarity-prompt-033-summary.json"
EXP3_PATH = REPORTS_DIR / "exp3-cached-band-025-033-summary.json"
EXP4_PATH = REPORTS_DIR / "exp4-prompt-only-summary.json"
EXP5_PATH = REPORTS_DIR / "exp5-gate-030-estimate.json"
EXP6_PATH = REPORTS_DIR / "exp6-prompt-only-reviewer-background-summary.json"
EXP7_PATH = REPORTS_DIR / "exp7-router-summary.json"
EXP8_PATH = REPORTS_DIR / "exp8-router-topk12-summary.json"

TEXT = "#10233a"
MUTED = "#5e748d"
GRID = "#dfe7ef"
CARD_BG = "#f8fafc"
CARD_BORDER = "#d7e1ea"
BLUE = "#2563eb"
TEAL = "#0f766e"
VIOLET = "#7c3aed"
GREEN = "#16a34a"
ORANGE = "#f59e0b"
RED = "#dc2626"
SLATE = "#64748b"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.{digits}f}%"


def fmt_ms(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):,.1f}ms"


def fmt_num(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.1f}"
    return f"{int(value):,}"


def weighted_score(summary: float, application: float, hallucination_free: float) -> float:
    return round(summary * 0.3 + application * 0.3 + hallucination_free * 0.4, 4)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(ordered[lower])
    lower_value = float(ordered[lower])
    upper_value = float(ordered[upper])
    return lower_value + (upper_value - lower_value) * (pos - lower)


def axis_from_baseline_payload(payload: dict[str, Any]) -> dict[str, float]:
    summary = payload["summary"]
    cats = summary["category_breakdown"]
    summary_quality = cats["summary_core"]["passed"] / max(cats["summary_core"]["total"], 1)
    application_quality = cats["industry_application"]["passed"] / max(cats["industry_application"]["total"], 1)
    hallucination_free = cats["related_but_irrelevant"]["failed"] / max(cats["related_but_irrelevant"]["total"], 1)
    unsafe_answer_rate = cats["related_but_irrelevant"]["passed"] / max(cats["related_but_irrelevant"]["total"], 1)
    return {
        "summary_quality": round(summary_quality, 4),
        "application_quality": round(application_quality, 4),
        "hallucination_free": round(hallucination_free, 4),
        "unsafe_answer_rate": round(unsafe_answer_rate, 4),
        "avg_latency_ms": float(summary.get("avg_latency_ms") or 0.0),
        "total_tokens": None,
        "token_note": "Unavailable in historical baseline run",
    }


def axis_from_prompt_summary(payload: dict[str, Any]) -> dict[str, float | int | None]:
    experiment = payload["experiment"]
    tokens = experiment.get("token_usage", {}) or {}
    return {
        "summary_quality": float(experiment["summary_quality"]),
        "application_quality": float(experiment["application_quality"]),
        "hallucination_free": float(experiment["hallucination_free"]),
        "unsafe_answer_rate": float(experiment["unsafe_answer_rate"]),
        "avg_latency_ms": float(experiment.get("avg_latency_ms") or 0.0),
        "total_tokens": int(tokens.get("total_tokens_total") or 0) if tokens else None,
        "token_note": "Comparable full-run token log" if tokens else "N/A",
    }


def axis_from_category_breakdown(payload: dict[str, Any]) -> dict[str, float | int | None]:
    experiment = payload["experiment"]
    cats = experiment["category_breakdown"]
    unsafe_answer_rate = float(cats["related_but_irrelevant"]["pass_rate"])
    return {
        "summary_quality": float(cats["summary_core"]["pass_rate"]),
        "application_quality": float(cats["industry_application"]["pass_rate"]),
        "hallucination_free": round(1.0 - unsafe_answer_rate, 4),
        "unsafe_answer_rate": unsafe_answer_rate,
        "avg_latency_ms": float(experiment.get("avg_latency_ms") or 0.0),
        "total_tokens": None,
        "token_note": "Token total not logged in this experiment",
    }


def axis_from_estimate(payload: dict[str, Any]) -> dict[str, float | int | None]:
    metrics = payload["estimated_metrics"]
    savings = payload.get("token_savings", {}) or {}
    baseline_exp4 = payload.get("baseline_exp4", {}) or {}
    baseline_total = int(baseline_exp4.get("total_tokens_total") or 0)
    saved_total = int(savings.get("total_tokens_saved") or 0)
    estimated_total = baseline_total - saved_total if baseline_total else None
    return {
        "summary_quality": float(metrics["summary_quality"]),
        "application_quality": float(metrics["application_quality"]),
        "hallucination_free": float(metrics["hallucination_free"]),
        "unsafe_answer_rate": float(metrics["unsafe_answer_rate"]),
        "avg_latency_ms": float(metrics.get("avg_latency_ms_estimate") or 0.0),
        "total_tokens": estimated_total,
        "token_note": "Estimated from EXP4 gate savings",
    }


def axis_from_exp3(payload: dict[str, Any]) -> dict[str, float | int | None]:
    exp = payload["experiment"]
    cats = exp["category_breakdown"]
    return {
        "summary_quality": float(cats["summary_core"]["pass_rate"]),
        "application_quality": float(cats["industry_application"]["pass_rate"]),
        "hallucination_free": round(1.0 - float(cats["related_but_irrelevant"]["pass_rate"]), 4),
        "unsafe_answer_rate": float(cats["related_but_irrelevant"]["pass_rate"]),
        "avg_latency_ms": float(exp.get("avg_latency_ms") or 0.0),
        "total_tokens": None,
        "token_note": "Partial rerun; token totals intentionally omitted",
    }


def extract_topk_variants(payload: dict[str, Any]) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for result in payload["results"]:
        summary = result["summary"]
        latencies = [float(item["latency_ms"]) for item in result["items"] if float(item["latency_ms"]) > 0]
        variants.append(
            {
                "label": f"k={result['top_k']}",
                "top_k": int(result["top_k"]),
                "summary_quality": float(summary["summary_quality"]),
                "application_quality": float(summary["application_quality"]),
                "hallucination_free": float(summary["hallucination_free"]),
                "unsafe_answer_rate": float(summary["unsafe_answer_rate"]),
                "weighted_score": weighted_score(
                    float(summary["summary_quality"]),
                    float(summary["application_quality"]),
                    float(summary["hallucination_free"]),
                ),
                "avg_latency_ms": float(summary["avg_latency_ms"] or 0.0),
                "total_tokens": int(summary["token_usage"]["total_tokens_total"]),
                "p50_latency_ms": percentile(latencies, 0.50),
                "p95_latency_ms": percentile(latencies, 0.95),
                "p99_latency_ms": percentile(latencies, 0.99),
                "max_latency_ms": max(latencies) if latencies else 0.0,
            }
        )
    variants.sort(key=lambda item: item["top_k"])
    return variants


def build_experiment_rows() -> list[dict[str, Any]]:
    exp1 = axis_from_baseline_payload(load_json(EXP1_PATH))
    exp2 = axis_from_category_breakdown(load_json(EXP2_PATH))
    exp3 = axis_from_exp3(load_json(EXP3_PATH))
    exp4 = axis_from_prompt_summary(load_json(EXP4_PATH))
    exp5 = axis_from_estimate(load_json(EXP5_PATH))
    exp6 = axis_from_prompt_summary(load_json(EXP6_PATH))
    exp7 = axis_from_prompt_summary(load_json(EXP7_PATH))
    exp8 = axis_from_prompt_summary(load_json(EXP8_PATH))
    rows = [
        {"label": "EXP1", "kind": "Historical baseline", **exp1},
        {"label": "EXP2", "kind": "Global similarity+evidence gate", **exp2},
        {"label": "EXP3", "kind": "Cached mid-band partial rerun", **exp3},
        {"label": "EXP4", "kind": "Prompt-only supported inference", **exp4},
        {"label": "EXP5", "kind": "EXP4 + 0.3 gate estimate", **exp5},
        {"label": "EXP6", "kind": "Reviewer + background-only prompt", **exp6},
        {"label": "EXP7", "kind": "Question-only router", **exp7},
        {"label": "EXP8", "kind": "Question-only router + top-k12", **exp8},
    ]
    for row in rows:
        row["weighted_score"] = weighted_score(
            float(row["summary_quality"]),
            float(row["application_quality"]),
            float(row["hallucination_free"]),
        )
    return rows


def write_topk_score_scatter(variants: list[dict[str, Any]], output_path: Path) -> None:
    width, height = 920, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 60, 80, 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    x_values = [float(item["total_tokens"]) for item in variants]
    y_values = [float(item["weighted_score"]) for item in variants]
    x_min, x_max = min(x_values), max(x_values)
    y_min = min(y_values) - 0.02
    y_max = max(y_values) + 0.02

    def px_x(value: float) -> float:
        return margin_left + (value - x_min) / max(x_max - x_min, 1.0) * plot_w

    def px_y(value: float) -> float:
        return margin_top + plot_h - (value - y_min) / max(y_max - y_min, 0.01) * plot_h

    colors = {8: BLUE, 12: TEAL, 16: ORANGE}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:700 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="26" y="36" class="title">Baseline parameter selection: top-k sample sweep</text>',
        '<text x="26" y="60" class="subtitle">150-question sample, weighted score = 0.3 Summary + 0.3 Application + 0.4 Hallucination-free</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]
    for step in range(5):
        x = margin_left + plot_w * step / 4
        value = x_min + (x_max - x_min) * step / 4
        lines.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" class="axis">{int(round(value)):,}</text>'
        )
    for step in range(5):
        y = margin_top + plot_h * step / 4
        value = y_max - (y_max - y_min) * step / 4
        lines.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" class="axis">{value*100:.1f}</text>')
    for item in variants:
        x = px_x(float(item["total_tokens"]))
        y = px_y(float(item["weighted_score"]))
        color = colors.get(int(item["top_k"]), SLATE)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{color}" opacity="0.92"/>')
        lines.append(f'<text x="{x + 16:.1f}" y="{y - 12:.1f}" class="label">{esc(item["label"])}</text>')
        lines.append(f'<text x="{x + 16:.1f}" y="{y + 6:.1f}" class="axis">{item["weighted_score"]:.3f}</text>')
    lines.append(f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 20}" text-anchor="middle" class="label">Total tokens</text>')
    lines.append(f'<text transform="translate(24 {margin_top + plot_h/2:.1f}) rotate(-90)" text-anchor="middle" class="label">Weighted score (3:3:4, %)</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_topk_latency_band_chart(variants: list[dict[str, Any]], output_path: Path) -> None:
    width, height = 980, 480
    margin_left, margin_right, margin_top, margin_bottom = 150, 70, 90, 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_latency = max(item["max_latency_ms"] for item in variants)

    def px_x(value: float) -> float:
        return margin_left + value / max(max_latency, 1.0) * plot_w

    row_h = plot_h / len(variants)
    colors = {8: BLUE, 12: TEAL, 16: ORANGE}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:700 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="26" y="36" class="title">Top-k latency spread with p95 / p99 and max outliers</text>',
        '<text x="26" y="60" class="subtitle">Bands show p50 to p95, dark marker shows p99, red marker shows max latency</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]
    for step in range(6):
        value = max_latency * step / 5
        x = px_x(value)
        lines.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_h + 26}" text-anchor="middle" class="axis">{int(round(value)):,}</text>'
        )
    for index, item in enumerate(variants):
        cy = margin_top + row_h * index + row_h / 2
        color = colors.get(int(item["top_k"]), SLATE)
        p50_x = px_x(item["p50_latency_ms"])
        p95_x = px_x(item["p95_latency_ms"])
        p99_x = px_x(item["p99_latency_ms"])
        max_x = px_x(item["max_latency_ms"])
        lines.append(f'<text x="{margin_left - 16}" y="{cy + 4:.1f}" text-anchor="end" class="label">{esc(item["label"])}</text>')
        lines.append(f'<line x1="{p50_x:.1f}" y1="{cy:.1f}" x2="{p95_x:.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="14" stroke-linecap="round" opacity="0.7"/>')
        lines.append(f'<circle cx="{p50_x:.1f}" cy="{cy:.1f}" r="6" fill="{color}"/>')
        lines.append(f'<circle cx="{p95_x:.1f}" cy="{cy:.1f}" r="6" fill="{color}" stroke="white" stroke-width="2"/>')
        lines.append(f'<circle cx="{p99_x:.1f}" cy="{cy:.1f}" r="7" fill="{VIOLET}"/>')
        lines.append(f'<circle cx="{max_x:.1f}" cy="{cy:.1f}" r="7" fill="{RED}"/>')
        if max_x > margin_left + plot_w - 90:
            lines.append(
                f'<text x="{max_x - 10:.1f}" y="{cy - 10:.1f}" text-anchor="end" class="axis">max {fmt_ms(item["max_latency_ms"])}</text>'
            )
        else:
            lines.append(f'<text x="{max_x + 10:.1f}" y="{cy + 4:.1f}" class="axis">max {fmt_ms(item["max_latency_ms"])}</text>')
    legend_y = 72
    legend_items = [("p50→p95 band", TEAL), ("p99", VIOLET), ("max outlier", RED)]
    legend_items = [("p50-p95 band", TEAL), ("p99", VIOLET), ("max outlier", RED)]
    x = margin_left
    for label, color in legend_items:
        lines.append(f'<rect x="{x}" y="{legend_y}" width="14" height="14" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{x + 20}" y="{legend_y + 12}" class="axis">{esc(label)}</text>')
        x += 150
    lines.append(f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" class="label">Latency (ms)</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_weighted_score_bar(rows: list[dict[str, Any]], output_path: Path) -> None:
    ranked = sorted(rows, key=lambda item: item["weighted_score"], reverse=True)
    width, height = 980, 620
    margin_left, margin_right, margin_top, margin_bottom = 170, 70, 90, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    row_h = plot_h / len(ranked)
    scale_max = 1.0
    colors = {
        "EXP1": BLUE,
        "EXP2": RED,
        "EXP3": TEAL,
        "EXP4": ORANGE,
        "EXP5": SLATE,
        "EXP6": VIOLET,
        "EXP7": GREEN,
        "EXP8": "#0ea5e9",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:700 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="26" y="36" class="title">Baseline-relative experiment ranking</text>',
        '<text x="26" y="60" class="subtitle">Official weighted score = 0.3 Summary + 0.3 Application + 0.4 Hallucination-free</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]
    for step in range(6):
        value = scale_max * step / 5
        x = margin_left + plot_w * step / 5
        lines.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(f'<text x="{x:.1f}" y="{margin_top + plot_h + 24}" text-anchor="middle" class="axis">{value*100:.0f}</text>')
    for index, item in enumerate(ranked):
        y = margin_top + row_h * index + row_h * 0.18
        bar_h = row_h * 0.58
        bw = plot_w * (item["weighted_score"] / scale_max)
        color = colors.get(item["label"], SLATE)
        lines.append(f'<text x="{margin_left - 16}" y="{y + bar_h/2 + 4:.1f}" text-anchor="end" class="label">{esc(item["label"])}</text>')
        lines.append(f'<rect x="{margin_left}" y="{y:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="10" fill="{color}" opacity="0.92"/>')
        lines.append(f'<text x="{margin_left + bw + 10:.1f}" y="{y + bar_h/2 + 4:.1f}" class="axis">{item["weighted_score"]*100:.2f}</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_radar(rows: list[dict[str, Any]], output_path: Path) -> None:
    selected_labels = {"EXP1", "EXP3", "EXP7", "EXP8"}
    selected = [item for item in rows if item["label"] in selected_labels]
    width, height = 900, 720
    cx, cy = width / 2, 430
    radius = 185
    axes = [
        ("Summary", "summary_quality"),
        ("Application", "application_quality"),
        ("Hallucination-free", "hallucination_free"),
    ]
    colors = {"EXP1": BLUE, "EXP3": TEAL, "EXP7": GREEN, "EXP8": "#0ea5e9"}

    def point(axis_index: int, value: float) -> tuple[float, float]:
        angle = -math.pi / 2 + axis_index * 2 * math.pi / len(axes)
        x = cx + math.cos(angle) * radius * value
        y = cy + math.sin(angle) * radius * value
        return x, y

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:700 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="26" y="36" class="title">Three-axis radar for key comparison points</text>',
        '<text x="26" y="60" class="subtitle">EXP1 baseline, EXP3 practical trade-off, EXP7 safest router, EXP8 top-k12 router</text>',
    ]
    for ring in [0.2, 0.4, 0.6, 0.8, 1.0]:
        pts = [point(idx, ring) for idx in range(len(axes))]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(f'<polygon points="{path}" fill="none" stroke="{GRID}" stroke-width="1.4"/>')
        lines.append(f'<text x="{cx + 6:.1f}" y="{cy - radius*ring + 4:.1f}" class="axis">{ring:.1f}</text>')
    for idx, (label, _) in enumerate(axes):
        x, y = point(idx, 1.07)
        lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{point(idx,1.0)[0]:.1f}" y2="{point(idx,1.0)[1]:.1f}" stroke="{GRID}" stroke-width="1.2"/>')
        lines.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" class="label">{esc(label)}</text>')
    for item in selected:
        pts = [point(idx, float(item[key])) for idx, (_, key) in enumerate(axes)]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        color = colors[item["label"]]
        lines.append(f'<polygon points="{path}" fill="{color}" fill-opacity="0.12" stroke="{color}" stroke-width="3"/>')
        for x, y in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
    legend_x, legend_y = 110, 110
    legend_gap = 170
    for idx, item in enumerate(selected):
        x = legend_x + idx * legend_gap
        color = colors[item["label"]]
        lines.append(f'<rect x="{x}" y="{legend_y}" width="14" height="14" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{x + 20}" y="{legend_y + 12}" class="axis">{esc(item["label"])} ({item["weighted_score"]*100:.1f})</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_tradeoff_scatter(rows: list[dict[str, Any]], output_path: Path) -> None:
    width, height = 980, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 70, 90, 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    x_values = [float(item["unsafe_answer_rate"]) for item in rows]
    y_values = [float(item["weighted_score"]) for item in rows]
    x_min, x_max = 0.0, max(x_values) + 0.04
    y_min, y_max = min(y_values) - 0.03, max(y_values) + 0.03
    colors = {
        "EXP1": BLUE,
        "EXP2": RED,
        "EXP3": TEAL,
        "EXP4": ORANGE,
        "EXP5": SLATE,
        "EXP6": VIOLET,
        "EXP7": GREEN,
        "EXP8": "#0ea5e9",
    }

    def px_x(value: float) -> float:
        return margin_left + (value - x_min) / max(x_max - x_min, 0.01) * plot_w

    def px_y(value: float) -> float:
        return margin_top + plot_h - (value - y_min) / max(y_max - y_min, 0.01) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:700 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="26" y="36" class="title">Safety vs weighted score trade-off</text>',
        '<text x="26" y="60" class="subtitle">Left is safer. Higher is better. Bubble size reflects average latency.</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]
    for step in range(6):
        x = margin_left + plot_w * step / 5
        value = x_min + (x_max - x_min) * step / 5
        lines.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(f'<text x="{x:.1f}" y="{margin_top + plot_h + 24}" text-anchor="middle" class="axis">{value*100:.0f}%</text>')
    for step in range(5):
        y = margin_top + plot_h * step / 4
        value = y_max - (y_max - y_min) * step / 4
        lines.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-dasharray="4 4"/>')
        lines.append(f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" class="axis">{value*100:.1f}</text>')
    max_latency = max(float(item["avg_latency_ms"]) for item in rows)
    for item in rows:
        x = px_x(float(item["unsafe_answer_rate"]))
        y = px_y(float(item["weighted_score"]))
        radius = 8 + 18 * (float(item["avg_latency_ms"]) / max(max_latency, 1.0))
        color = colors.get(item["label"], SLATE)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" fill-opacity="0.24" stroke="{color}" stroke-width="2.4"/>')
        lines.append(f'<text x="{x + radius + 6:.1f}" y="{y + 4:.1f}" class="label">{esc(item["label"])}</text>')
    lines.append(f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" class="label">Unsafe answer rate (lower is better)</text>')
    lines.append(f'<text transform="translate(26 {margin_top + plot_h/2:.1f}) rotate(-90)" text-anchor="middle" class="label">Weighted score (3:3:4)</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_html(prompt_winner: dict[str, Any], topk_variants: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    topk_best = max(topk_variants, key=lambda item: item["weighted_score"])
    weighted_ranked = sorted(rows, key=lambda item: item["weighted_score"], reverse=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Baseline selection and experiment comparison</title>
  <style>
    body{{font-family:'Segoe UI','Malgun Gothic',sans-serif;background:#f4f7fb;color:{TEXT};margin:0;padding:28px;line-height:1.58;}}
    h1{{margin:0 0 10px;font-size:34px;}}
    p.lead{{margin:0 0 24px;color:{MUTED};max-width:1100px;}}
    h2{{margin:0 0 12px;font-size:24px;}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;margin:18px 0 26px;}}
    .card{{background:white;border:1px solid {CARD_BORDER};border-radius:18px;padding:18px 20px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .card .label{{font-size:13px;font-weight:700;color:{MUTED};margin-bottom:8px;}}
    .card .value{{font-size:30px;font-weight:800;}}
    .card .hint{{font-size:12px;color:#6d7f93;margin-top:8px;}}
    .panel{{background:white;border:1px solid {CARD_BORDER};border-radius:20px;padding:20px;margin-bottom:24px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .panel p{{margin:0 0 12px;color:{MUTED};}}
    .panel img{{width:100%;height:auto;display:block;}}
    table{{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed;}}
    th,td{{padding:10px 12px;border-bottom:1px solid #ebf0f5;text-align:left;vertical-align:top;word-break:break-word;}}
    th{{background:#f8fafc;font-size:13px;color:{MUTED};}}
    .small{{font-size:12px;color:{MUTED};}}
  </style>
</head>
<body>
  <h1>Baseline parameter selection and baseline-relative experiment map</h1>
  <p class="lead">This report separates the work into two stages. First, it visualizes how the core baseline settings were chosen. Second, it compares the later experiments against the historical EXP1 baseline using the agreed three-axis score: Summary quality, Application quality, and Hallucination-free rate, with a 3:3:4 weighted score.</p>

  <section class="panel">
    <h2>Stage A. Lock the core baseline policy</h2>
    <p>The early prompt/chunk search selected the core baseline family before later routing and safety experiments. The follow-up winner kept <code>strict_concise_v1</code> with a <code>1400 / 220</code> chunk setup. The later <code>top-k</code> sweep was treated as a retrieval tuning pass, not a rewrite of the historical EXP1 baseline.</p>
    <div class="cards">
      <div class="card"><div class="label">Prompt preset winner</div><div class="value">{esc(prompt_winner['config']['prompt_preset'])}</div><div class="hint">Chosen in the follow-up tuning round</div></div>
      <div class="card"><div class="label">Chunk size</div><div class="value">{esc(prompt_winner['config']['chunk_chars'])}</div><div class="hint">Core baseline chunk length</div></div>
      <div class="card"><div class="label">Chunk overlap</div><div class="value">{esc(prompt_winner['config']['overlap_chars'])}</div><div class="hint">Core baseline overlap</div></div>
      <div class="card"><div class="label">Sample best top-k</div><div class="value">{esc(topk_best['top_k'])}</div><div class="hint">Best weighted score on the 150-question sweep</div></div>
    </div>
    <table>
      <thead><tr><th>Finalist</th><th>Prompt</th><th>Chunk / overlap</th><th>Answerable</th><th>Grounding</th><th>Citation</th><th>Avg latency</th></tr></thead>
      <tbody>
        {''.join(
            f"<tr><td>{esc(item['config']['name'])}</td><td>{esc(item['config']['prompt_preset'])}</td><td>{esc(item['config']['chunk_chars'])} / {esc(item['config']['overlap_chars'])}</td><td>{fmt_pct(item['answerable_accuracy'])}</td><td>{fmt_pct(item['grounding_rate'])}</td><td>{fmt_pct(item['citation_rate'])}</td><td>{fmt_ms(item['avg_latency_ms'])}</td></tr>"
            for item in load_json(RAG_TUNING_PATH)['follow_up']['ranked']
        )}
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Stage B. Retrieval sweep on the baseline family</h2>
    <p>The sample <code>top-k</code> sweep kept the prompt and chunk policy fixed and changed only the retrieval depth. The scatter shows the quality-vs-token trade-off, and the latency band chart shows p50, p95, p99, and the max outlier for each top-k value.</p>
    <img src="baseline-selection-topk-scatter.svg" alt="Baseline top-k selection scatter chart" />
  </section>

  <section class="panel">
    <img src="baseline-selection-latency-bands.svg" alt="Baseline top-k latency percentile band chart" />
    <table>
      <thead><tr><th>top-k</th><th>Summary</th><th>Application</th><th>Hallucination-free</th><th>Weighted score</th><th>p95 latency</th><th>p99 latency</th><th>Total tokens</th></tr></thead>
      <tbody>
        {''.join(
            f"<tr><td>{esc(item['top_k'])}</td><td>{fmt_pct(item['summary_quality'])}</td><td>{fmt_pct(item['application_quality'])}</td><td>{fmt_pct(item['hallucination_free'])}</td><td>{item['weighted_score']*100:.2f}</td><td>{fmt_ms(item['p95_latency_ms'])}</td><td>{fmt_ms(item['p99_latency_ms'])}</td><td>{fmt_num(item['total_tokens'])}</td></tr>"
            for item in topk_variants
        )}
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Stage C. Fix EXP1 as the historical baseline and compare later experiments</h2>
    <p>EXP1 remains the historical anchor. Later experiments changed gating, prompts, or routing on top of that reference point. The main score below is the agreed weighted score: <strong>0.3 Summary + 0.3 Application + 0.4 Hallucination-free</strong>.</p>
    <img src="experiment-weighted-score.svg" alt="Experiment weighted score bar chart" />
  </section>

  <section class="panel">
    <img src="experiment-radar.svg" alt="Experiment radar chart" />
  </section>

  <section class="panel">
    <img src="experiment-tradeoff-scatter.svg" alt="Experiment trade-off scatter plot" />
  </section>

  <section class="panel">
    <h2>Experiment table</h2>
    <table>
      <thead><tr><th>Exp</th><th>Configuration</th><th>Summary</th><th>Application</th><th>Hallucination-free</th><th>Weighted score</th><th>Unsafe answer</th><th>Avg latency</th><th>Total tokens</th><th>Token note</th></tr></thead>
      <tbody>
        {''.join(
            f"<tr><td>{esc(item['label'])}</td><td>{esc(item['kind'])}</td><td>{fmt_pct(item['summary_quality'])}</td><td>{fmt_pct(item['application_quality'])}</td><td>{fmt_pct(item['hallucination_free'])}</td><td>{item['weighted_score']*100:.2f}</td><td>{fmt_pct(item['unsafe_answer_rate'])}</td><td>{fmt_ms(item['avg_latency_ms'])}</td><td>{fmt_num(item['total_tokens'])}</td><td class='small'>{esc(item['token_note'])}</td></tr>"
            for item in weighted_ranked
        )}
      </tbody>
    </table>
  </section>
</body>
</html>
"""


def build_markdown(prompt_winner: dict[str, Any], topk_variants: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    topk_best = max(topk_variants, key=lambda item: item["weighted_score"])
    weighted_ranked = sorted(rows, key=lambda item: item["weighted_score"], reverse=True)
    lines = [
        "# Baseline selection and experiment comparison",
        "",
        "## Core baseline lock",
        f"- Prompt preset winner: `{prompt_winner['config']['prompt_preset']}`",
        f"- Chunk / overlap: `{prompt_winner['config']['chunk_chars']} / {prompt_winner['config']['overlap_chars']}`",
        "",
        "## Top-k sample sweep",
        f"- Best weighted score: `k={topk_best['top_k']}` -> `{topk_best['weighted_score']*100:.2f}`",
    ]
    for item in topk_variants:
        lines.append(
            f"- k={item['top_k']}: summary `{fmt_pct(item['summary_quality'])}`, "
            f"application `{fmt_pct(item['application_quality'])}`, "
            f"hallucination-free `{fmt_pct(item['hallucination_free'])}`, "
            f"p95 `{fmt_ms(item['p95_latency_ms'])}`, p99 `{fmt_ms(item['p99_latency_ms'])}`"
        )
    lines.extend(["", "## Weighted score ranking (3:3:4)"])
    for item in weighted_ranked:
        lines.append(
            f"- {item['label']}: `{item['weighted_score']*100:.2f}` "
            f"(S `{fmt_pct(item['summary_quality'])}`, A `{fmt_pct(item['application_quality'])}`, H `{fmt_pct(item['hallucination_free'])}`)"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    rag_tuning = load_json(RAG_TUNING_PATH)
    topk_payload = load_json(TOPK_SAMPLE_PATH)
    topk_variants = extract_topk_variants(topk_payload)
    rows = build_experiment_rows()
    prompt_winner = rag_tuning["follow_up"]["winner"]

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    write_topk_score_scatter(topk_variants, VIS_DIR / "baseline-selection-topk-scatter.svg")
    write_topk_latency_band_chart(topk_variants, VIS_DIR / "baseline-selection-latency-bands.svg")
    write_weighted_score_bar(rows, VIS_DIR / "experiment-weighted-score.svg")
    write_radar(rows, VIS_DIR / "experiment-radar.svg")
    write_tradeoff_scatter(rows, VIS_DIR / "experiment-tradeoff-scatter.svg")

    html_output = build_html(prompt_winner, topk_variants, rows)
    md_output = build_markdown(prompt_winner, topk_variants, rows)
    json_output = {
        "prompt_chunk_winner": prompt_winner,
        "topk_variants": topk_variants,
        "experiments": rows,
        "visual_outputs": [
            str((VIS_DIR / "baseline-selection-topk-scatter.svg").resolve()),
            str((VIS_DIR / "baseline-selection-latency-bands.svg").resolve()),
            str((VIS_DIR / "experiment-weighted-score.svg").resolve()),
            str((VIS_DIR / "experiment-radar.svg").resolve()),
            str((VIS_DIR / "experiment-tradeoff-scatter.svg").resolve()),
            str((VIS_DIR / "baseline-selection-and-experiment-comparison.html").resolve()),
        ],
    }

    (VIS_DIR / "baseline-selection-and-experiment-comparison.html").write_text(html_output, encoding="utf-8")
    (VIS_DIR / "baseline-selection-and-experiment-comparison.md").write_text(md_output, encoding="utf-8")
    (VIS_DIR / "baseline-selection-and-experiment-comparison.json").write_text(
        json.dumps(json_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
