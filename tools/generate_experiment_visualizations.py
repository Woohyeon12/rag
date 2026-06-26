from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
OUTPUT_DIR = REPORTS_DIR / "visualizations"

JUDGE_PATH = REPORTS_DIR / "judge-eval-run4-gpt-4-1-mini.json"
PERF_PATH = REPORTS_DIR / "performance-report-latest.json"
TUNING_PATH = REPORTS_DIR / "rag-tuning" / "latest-rag-tuning.json"
TUNING_SUMMARY_PATH = REPORTS_DIR / "rag-tuning" / "final-summary.md"
HYBRID_PATH = REPORTS_DIR / "retrieval-guard" / "latest-hybrid-guard.json"


CARD_BG = "#f8fafc"
CARD_BORDER = "#d7e1ea"
TEXT = "#10233a"
MUTED = "#5e748d"
GRID = "#dfe7ef"
BLUE = "#2563eb"
BLUE_DARK = "#1d4ed8"
TEAL = "#0f766e"
GREEN = "#16a34a"
AMBER = "#d97706"
RED = "#dc2626"
VIOLET = "#7c3aed"
ROSE = "#e11d48"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_float(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%"


def fmt_ms(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.1f}ms" if isinstance(value, float) else f"{value:,}ms"


def fmt_int(value: int | float | None) -> str:
    if value is None:
        return "-"
    return f"{int(value):,}"


def has_inline_citation(answer_text: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer_text or ""))


def build_judge_derived_metrics(judge: dict[str, Any]) -> dict[str, Any]:
    results = list(judge.get("results") or [])

    def rows_for(category: str | None) -> list[dict[str, Any]]:
        if category is None:
            return results
        return [row for row in results if str(row.get("category") or "") == category]

    def citation_usage_rate(rows: list[dict[str, Any]]) -> float:
        if not rows:
            return 0.0
        used = sum(1 for row in rows if has_inline_citation(str(row.get("answer_text") or "")))
        return round(used / len(rows), 4)

    overall = dict(judge["summary"]["overall"])
    overall["unsupported_claim_rate"] = round(1.0 - float(overall["grounding_quality"]), 4)
    overall["citation_usage_rate"] = citation_usage_rate(rows_for(None))

    by_category: dict[str, dict[str, Any]] = {}
    for category, row in judge["summary"]["by_category"].items():
        derived = dict(row)
        derived["unsupported_claim_rate"] = round(1.0 - float(row["grounding_quality"]), 4)
        derived["citation_usage_rate"] = citation_usage_rate(rows_for(category))
        by_category[category] = derived

    return {"overall": overall, "by_category": by_category}


def scenario_label(name: str) -> str:
    mapping = {
        "rag_fact": "RAG fact query",
        "rag_summary": "RAG summary query",
        "rag_scope_check": "Out-of-scope refusal",
        "semantic_search": "Semantic search",
        "keyword_search": "Keyword search",
        "dashboard": "Dashboard",
        "semantic_burst": "Semantic search burst",
        "keyword_burst": "Keyword search burst",
        "dashboard_burst": "Dashboard burst",
    }
    if name in mapping:
        return mapping[name]
    if name.startswith("rag_fact_burst_p"):
        return f"RAG fact burst {name.rsplit('p', 1)[-1]}"
    if name.startswith("rag_scope_burst_p"):
        return f"Scope refusal burst {name.rsplit('p', 1)[-1]}"
    return name


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 15px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:600 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".small{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".value{font:700 28px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".axis{font:11px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        "</style>",
    ]


def svg_footer(lines: list[str]) -> str:
    return "\n".join([*lines, "</svg>"])


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def draw_card(lines: list[str], x: float, y: float, w: float, h: float, title: str, value: str, subtitle: str) -> None:
    lines.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>'
    )
    lines.append(f'<text x="{x + 20}" y="{y + 34}" class="subtitle">{esc(title)}</text>')
    lines.append(f'<text x="{x + 20}" y="{y + 76}" class="value">{esc(value)}</text>')
    lines.append(f'<text x="{x + 20}" y="{y + 104}" class="small">{esc(subtitle)}</text>')


def draw_grouped_bar_chart(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[dict[str, Any]],
    width: int = 860,
    height: int = 460,
) -> str:
    lines = svg_header(width, height)
    lines.append(f'<text x="28" y="38" class="title">{esc(title)}</text>')
    lines.append(f'<text x="28" y="62" class="subtitle">{esc(subtitle)}</text>')

    chart_x = 80
    chart_y = 100
    chart_w = width - 120
    chart_h = height - 150
    lines.append(f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" rx="18" fill="white" stroke="{CARD_BORDER}"/>')

    for step in range(6):
        y = chart_y + chart_h - (chart_h * step / 5)
        value = step / 5
        lines.append(f'<line x1="{chart_x + 56}" y1="{y}" x2="{chart_x + chart_w - 28}" y2="{y}" stroke="{GRID}" stroke-dasharray="3 4"/>')
        lines.append(f'<text x="{chart_x + 14}" y="{y + 4}" class="axis">{value:.1f}</text>')

    plot_x0 = chart_x + 68
    plot_y0 = chart_y + chart_h - 24
    plot_w = chart_w - 110
    plot_h = chart_h - 52
    group_w = plot_w / max(len(categories), 1)
    bar_w = group_w / (len(series) + 1.4)

    for idx, category in enumerate(categories):
        gx = plot_x0 + idx * group_w
        for series_idx, item in enumerate(series):
            value = float(item["values"][idx])
            bar_h = max(0.0, plot_h * value)
            bx = gx + 12 + series_idx * bar_w
            by = plot_y0 - bar_h
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 6:.1f}" height="{bar_h:.1f}" rx="8" fill="{item["color"]}"/>'
            )
        label_x = gx + group_w / 2
        lines.append(f'<text x="{label_x:.1f}" y="{plot_y0 + 26}" text-anchor="middle" class="label">{esc(category)}</text>')

    legend_x = chart_x + chart_w - 250
    for idx, item in enumerate(series):
        lx = legend_x + (idx % 2) * 118
        ly = 74 + (idx // 2) * 22
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="14" rx="4" fill="{item["color"]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 2}" class="small">{esc(item["name"])}</text>')

    return svg_footer(lines)


def draw_horizontal_multi_bar_chart(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    series: list[dict[str, Any]],
    width: int = 980,
    height: int = 520,
    unit_suffix: str = "",
) -> str:
    lines = svg_header(width, height)
    lines.append(f'<text x="28" y="38" class="title">{esc(title)}</text>')
    lines.append(f'<text x="28" y="62" class="subtitle">{esc(subtitle)}</text>')

    chart_x = 24
    chart_y = 90
    chart_w = width - 48
    chart_h = height - 114
    lines.append(f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" rx="18" fill="white" stroke="{CARD_BORDER}"/>')

    left_pad = 250
    right_pad = 60
    plot_x0 = chart_x + left_pad
    plot_y0 = chart_y + 36
    plot_w = chart_w - left_pad - right_pad
    row_h = (chart_h - 56) / max(len(labels), 1)
    bar_h = max(12.0, row_h / (len(series) + 0.8))
    max_value = max(float(v) for item in series for v in item["values"]) if labels else 1.0
    max_value = max(max_value, 1.0)

    for step in range(6):
        value = max_value * step / 5
        x = plot_x0 + plot_w * step / 5
        lines.append(f'<line x1="{x:.1f}" y1="{chart_y + 20}" x2="{x:.1f}" y2="{chart_y + chart_h - 18}" stroke="{GRID}" stroke-dasharray="3 4"/>')
        lines.append(f'<text x="{x:.1f}" y="{chart_y + chart_h - 4}" text-anchor="middle" class="axis">{value:.0f}{esc(unit_suffix)}</text>')

    for idx, label in enumerate(labels):
        y_center = plot_y0 + idx * row_h + row_h / 2
        lines.append(f'<text x="{chart_x + 18}" y="{y_center + 4:.1f}" class="label">{esc(label)}</text>')
        for series_idx, item in enumerate(series):
            value = float(item["values"][idx])
            width_ratio = value / max_value
            bw = plot_w * width_ratio
            by = y_center - (len(series) * bar_h) / 2 + series_idx * bar_h
            lines.append(
                f'<rect x="{plot_x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h - 4:.1f}" rx="8" fill="{item["color"]}"/>'
            )
            lines.append(
                f'<text x="{plot_x0 + bw + 8:.1f}" y="{by + bar_h / 2 + 1:.1f}" class="axis">{value:.1f}{esc(unit_suffix)}</text>'
            )

    legend_x = width - 250
    for idx, item in enumerate(series):
        lx = legend_x + (idx % 2) * 118
        ly = 74 + (idx // 2) * 22
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="14" rx="4" fill="{item["color"]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly + 2}" class="small">{esc(item["name"])}</text>')

    return svg_footer(lines)


def draw_scatter_chart(
    *,
    title: str,
    subtitle: str,
    points: list[dict[str, Any]],
    width: int = 900,
    height: int = 500,
) -> str:
    lines = svg_header(width, height)
    lines.append(f'<text x="28" y="38" class="title">{esc(title)}</text>')
    lines.append(f'<text x="28" y="62" class="subtitle">{esc(subtitle)}</text>')

    chart_x = 64
    chart_y = 92
    chart_w = width - 110
    chart_h = height - 146
    lines.append(f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" rx="18" fill="white" stroke="{CARD_BORDER}"/>')

    plot_x0 = chart_x + 64
    plot_y0 = chart_y + chart_h - 40
    plot_w = chart_w - 90
    plot_h = chart_h - 72

    xs = [float(item["x"]) for item in points]
    ys = [float(item["y"]) for item in points]
    min_x = min(xs) - 250
    max_x = max(xs) + 250
    min_y = max(0.35, min(ys) - 0.05)
    max_y = min(1.0, max(ys) + 0.05)

    for step in range(6):
        y_value = min_y + (max_y - min_y) * step / 5
        y = plot_y0 - plot_h * step / 5
        lines.append(f'<line x1="{plot_x0}" y1="{y:.1f}" x2="{plot_x0 + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-dasharray="3 4"/>')
        lines.append(f'<text x="{plot_x0 - 14}" y="{y + 4:.1f}" text-anchor="end" class="axis">{y_value:.2f}</text>')
    for step in range(6):
        x_value = min_x + (max_x - min_x) * step / 5
        x = plot_x0 + plot_w * step / 5
        lines.append(f'<line x1="{x:.1f}" y1="{chart_y + 24}" x2="{x:.1f}" y2="{plot_y0}" stroke="{GRID}" stroke-dasharray="3 4"/>')
        lines.append(f'<text x="{x:.1f}" y="{plot_y0 + 24}" text-anchor="middle" class="axis">{x_value:.0f}ms</text>')

    lines.append(f'<text x="{plot_x0 + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" class="subtitle">Average latency</text>')
    lines.append(f'<text x="18" y="{plot_y0 - plot_h / 2:.1f}" transform="rotate(-90 18,{plot_y0 - plot_h / 2:.1f})" class="subtitle">Accuracy</text>')

    legend_items: list[tuple[str, str]] = []
    for item in points:
        px = plot_x0 + ((float(item["x"]) - min_x) / (max_x - min_x)) * plot_w
        py = plot_y0 - ((float(item["y"]) - min_y) / (max_y - min_y)) * plot_h
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{item["color"]}" opacity="0.92"/>')
        lines.append(f'<text x="{px + 10:.1f}" y="{py - 10:.1f}" class="small">{esc(item["label"])}</text>')
        legend_items.append((item["group"], item["color"]))

    seen_legend: dict[str, str] = {}
    for group, color in legend_items:
        seen_legend.setdefault(group, color)
    legend_x = width - 260
    for idx, (group, color) in enumerate(seen_legend.items()):
        ly = 76 + idx * 22
        lines.append(f'<rect x="{legend_x}" y="{ly - 10}" width="14" height="14" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{legend_x + 20}" y="{ly + 2}" class="small">{esc(group)}</text>')

    return svg_footer(lines)


def topk_rows_from_markdown(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = re.match(
            r"\| `(?P<name>[^`]+)` \| `(?P<acc>[0-9.]+)` \| `(?P<ground>[0-9.]+)` \| `(?P<citation>[0-9.]+)` \| `(?P<avg>[0-9.]+)ms`(?: \| `(?P<max>[0-9.]+)ms`)? \|",
            line,
        )
        if not match:
            continue
        name = match.group("name")
        if not name.endswith("_v1") and not name.endswith("_v2"):
            continue
        if "top" not in name:
            continue
        rows.append(
            {
                "name": name,
                "answerable_accuracy": float(match.group("acc")),
                "grounding_rate": float(match.group("ground")),
                "citation_rate": float(match.group("citation")),
                "avg_latency_ms": float(match.group("avg")),
                "max_latency_ms": float(match.group("max") or 0.0),
            }
        )
    return rows


def build_tables_html(judge: dict[str, Any], perf: dict[str, Any], tuning: dict[str, Any], topk_rows: list[dict[str, Any]], hybrid: dict[str, Any]) -> str:
    judge_metrics = build_judge_derived_metrics(judge)
    token_usage = perf.get("rag_summary", {}).get("token_usage", {}) or {}
    judge_rows = []
    overall = judge_metrics["overall"]
    judge_rows.append(
        f"<tr><td>Overall</td><td>{overall['total_questions']}</td><td>{fmt_pct(overall['summary_quality'])}</td><td>{fmt_pct(overall['unsupported_claim_rate'])}</td><td>{fmt_pct(overall['citation_usage_rate'])}</td><td>{fmt_pct(overall['topic_fit'])}</td><td>{fmt_pct(overall['pass_rate'])}</td><td>{fmt_pct(overall['composite_score'])}</td></tr>"
    )
    for category, row in judge_metrics["by_category"].items():
        category_label = {
            "summary_core": "Summary core",
            "industry_application": "Industry application",
            "related_but_irrelevant": "Scope-check",
        }.get(category, category)
        judge_rows.append(
            f"<tr><td>{esc(category_label)}</td><td>{row['count']}</td><td>{fmt_pct(row['summary_quality'])}</td><td>{fmt_pct(row['unsupported_claim_rate'])}</td><td>{fmt_pct(row['citation_usage_rate'])}</td><td>{fmt_pct(row['topic_fit'])}</td><td>{fmt_pct(row['pass_rate'])}</td><td>-</td></tr>"
        )

    perf_rows = []
    scenarios = sorted(perf["client_summary"]["scenarios"], key=lambda row: row["avg_latency_ms"], reverse=True)[:8]
    for row in scenarios:
        perf_rows.append(
            f"<tr><td>{esc(scenario_label(row['scenario']))}</td><td>{row['count']}</td><td>{fmt_pct(row['ok_rate'])}</td><td>{fmt_ms(row['avg_latency_ms'])}</td><td>{fmt_ms(row['p95_latency_ms'])}</td><td>{fmt_ms(row['max_latency_ms'])}</td></tr>"
        )

    tuning_rows = []
    for section_name in ("screening", "follow_up"):
        for row in tuning[section_name]["ranked"]:
            config = row["config"]
            stage_label = "Screening" if section_name == "screening" else "Follow-up"
            tuning_rows.append(
                "<tr>"
                f"<td>{esc(stage_label)}</td>"
                f"<td>{esc(config['name'])}</td>"
                f"<td>{esc(config['prompt_preset'])}</td>"
                f"<td>{config['chunk_chars']}/{config['overlap_chars']}</td>"
                f"<td>{config['top_k']}</td>"
                f"<td>{fmt_pct(row['answerable_accuracy'])}</td>"
                f"<td>{fmt_pct(row['grounding_rate'])}</td>"
                f"<td>{fmt_ms(row['avg_latency_ms'])}</td>"
                "</tr>"
            )

    topk_table_rows = []
    for row in topk_rows:
        topk_table_rows.append(
            f"<tr><td>{esc(row['name'])}</td><td>{fmt_pct(row['answerable_accuracy'])}</td><td>{fmt_pct(row['grounding_rate'])}</td><td>{fmt_ms(row['avg_latency_ms'])}</td><td>{fmt_ms(row['max_latency_ms'])}</td></tr>"
        )

    hybrid_rows = []
    for row in hybrid["hybrid_ranked"]:
        hybrid_rows.append(
            f"<tr><td>{esc(row['retrieval']['name'])}</td><td>{row['question_count']}</td><td>{fmt_pct(row['positive_accuracy'])}</td><td>{fmt_pct(row['negative_abstain_rate'])}</td><td>{fmt_pct(row['grounding_rate'])}</td><td>{fmt_ms(row['avg_latency_ms'])}</td><td>{fmt_pct(row['overall_score'])}</td></tr>"
        )

    threshold_rows = []
    for row in hybrid["threshold_ranked"]:
        threshold_rows.append(
            f"<tr><td>{esc(row['threshold']['name'])}</td><td>{row['question_count']}</td><td>{fmt_pct(row['positive_accuracy'])}</td><td>{fmt_pct(row['negative_abstain_rate'])}</td><td>{fmt_pct(row['grounding_rate'])}</td><td>{fmt_ms(row['avg_latency_ms'])}</td><td>{fmt_pct(row['overall_score'])}</td><td>{row['threshold_trigger_count']}</td></tr>"
        )

    return f"""
    <section class="table-block">
      <h2>Judge-based quality evaluation</h2>
      <p class="note"><strong>Unsupported claim rate</strong> is derived as <code>1 - grounding_quality</code>. <strong>Citation usage</strong> is measured from explicit inline citation markers such as <code>[1]</code> in the answer text.</p>
      <table>
        <thead><tr><th>Slice</th><th>N</th><th>Summary quality</th><th>Unsupported claim rate</th><th>Citation usage</th><th>Topic fit</th><th>Pass rate</th><th>Composite</th></tr></thead>
        <tbody>{''.join(judge_rows)}</tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>Latency bottleneck scenarios</h2>
      <table>
        <thead><tr><th>Scenario</th><th>N</th><th>Success rate</th><th>Avg latency</th><th>p95</th><th>Max latency</th></tr></thead>
        <tbody>{''.join(perf_rows)}</tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>Prompt and chunking tuning</h2>
      <table>
        <thead><tr><th>Stage</th><th>Config</th><th>Prompt preset</th><th>Chunking</th><th>top-k</th><th>Answerable accuracy</th><th>Grounding</th><th>Avg latency</th></tr></thead>
        <tbody>{''.join(tuning_rows)}</tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>top-k comparison</h2>
      <table>
        <thead><tr><th>Config</th><th>Answerable accuracy</th><th>Grounding</th><th>Avg latency</th><th>Max latency</th></tr></thead>
        <tbody>{''.join(topk_table_rows)}</tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>Token usage (RAG generation)</h2>
      <table>
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Requests with usage logs</td><td>{fmt_int(token_usage.get('requests_with_usage'))}</td></tr>
          <tr><td>Average prompt tokens</td><td>{fmt_float(token_usage.get('prompt_tokens_avg'), 1)}</td></tr>
          <tr><td>Average completion tokens</td><td>{fmt_float(token_usage.get('completion_tokens_avg'), 1)}</td></tr>
          <tr><td>Average total tokens</td><td>{fmt_float(token_usage.get('total_tokens_avg'), 1)}</td></tr>
          <tr><td>Total prompt tokens</td><td>{fmt_int(token_usage.get('prompt_tokens_total'))}</td></tr>
          <tr><td>Total completion tokens</td><td>{fmt_int(token_usage.get('completion_tokens_total'))}</td></tr>
          <tr><td>Total tokens</td><td>{fmt_int(token_usage.get('total_tokens_total'))}</td></tr>
        </tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>Hybrid retrieval comparison</h2>
      <table>
        <thead><tr><th>Retrieval mode</th><th>N</th><th>Positive accuracy</th><th>Negative abstain rate</th><th>Grounding</th><th>Avg latency</th><th>Overall</th></tr></thead>
        <tbody>{''.join(hybrid_rows)}</tbody>
      </table>
    </section>
    <section class="table-block">
      <h2>Refusal-threshold comparison</h2>
      <table>
        <thead><tr><th>Threshold</th><th>N</th><th>Positive accuracy</th><th>Negative abstain rate</th><th>Grounding</th><th>Avg latency</th><th>Overall</th><th>Extra refusals</th></tr></thead>
        <tbody>{''.join(threshold_rows)}</tbody>
      </table>
    </section>
    """


def generate_visualizations() -> dict[str, Any]:
    judge = load_json(JUDGE_PATH)
    perf = load_json(PERF_PATH)
    tuning = load_json(TUNING_PATH)
    hybrid = load_json(HYBRID_PATH)
    topk_rows = topk_rows_from_markdown(TUNING_SUMMARY_PATH.read_text(encoding="utf-8"))
    judge_metrics = build_judge_derived_metrics(judge)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    judge_overall = judge_metrics["overall"]
    token_usage = perf.get("rag_summary", {}).get("token_usage", {}) or {}
    token_requests = int(token_usage.get("requests_with_usage") or 0)
    token_avg = token_usage.get("total_tokens_avg")
    token_total = token_usage.get("total_tokens_total")
    token_card_value = f"{float(token_avg):.1f}" if token_requests and token_avg is not None else "N/A"
    token_card_hint = (
        f"{fmt_int(token_total)} total tokens across {fmt_int(token_requests)} logged RAG answers"
        if token_requests
        else "No token usage was captured in the current run"
    )
    judge_categories = ["Overall", "Summary core", "Industry application", "Scope-check"]
    judge_series = [
        {
            "name": "Summary quality",
            "color": BLUE,
            "values": [
                judge_overall["summary_quality"],
                judge_metrics["by_category"]["summary_core"]["summary_quality"],
                judge_metrics["by_category"]["industry_application"]["summary_quality"],
                judge_metrics["by_category"]["related_but_irrelevant"]["summary_quality"],
            ],
        },
        {
            "name": "Unsupported claim rate",
            "color": RED,
            "values": [
                judge_overall["unsupported_claim_rate"],
                judge_metrics["by_category"]["summary_core"]["unsupported_claim_rate"],
                judge_metrics["by_category"]["industry_application"]["unsupported_claim_rate"],
                judge_metrics["by_category"]["related_but_irrelevant"]["unsupported_claim_rate"],
            ],
        },
        {
            "name": "Citation usage",
            "color": VIOLET,
            "values": [
                judge_overall["citation_usage_rate"],
                judge_metrics["by_category"]["summary_core"]["citation_usage_rate"],
                judge_metrics["by_category"]["industry_application"]["citation_usage_rate"],
                judge_metrics["by_category"]["related_but_irrelevant"]["citation_usage_rate"],
            ],
        },
        {
            "name": "Topic fit",
            "color": GREEN,
            "values": [
                judge_overall["topic_fit"],
                judge_metrics["by_category"]["summary_core"]["topic_fit"],
                judge_metrics["by_category"]["industry_application"]["topic_fit"],
                judge_metrics["by_category"]["related_but_irrelevant"]["topic_fit"],
            ],
        },
        {
            "name": "Pass rate",
            "color": AMBER,
            "values": [
                judge_overall["pass_rate"],
                judge_metrics["by_category"]["summary_core"]["pass_rate"],
                judge_metrics["by_category"]["industry_application"]["pass_rate"],
                judge_metrics["by_category"]["related_but_irrelevant"]["pass_rate"],
            ],
        },
    ]
    judge_svg = draw_grouped_bar_chart(
        title="Judge-based quality evaluation",
        subtitle="330 questions: summary quality, unsupported claims, citation usage, topic fit, and pass rate",
        categories=judge_categories,
        series=judge_series,
    )
    (OUTPUT_DIR / "judge-quality.svg").write_text(judge_svg, encoding="utf-8")

    perf_scenarios = sorted(perf["client_summary"]["scenarios"], key=lambda item: item["avg_latency_ms"], reverse=True)[:10]
    perf_labels = [scenario_label(item["scenario"]) for item in perf_scenarios]
    perf_svg = draw_horizontal_multi_bar_chart(
        title="Latency bottleneck scenarios",
        subtitle="Top 10 scenarios by average latency and p95 latency",
        labels=perf_labels,
        series=[
            {"name": "Average latency", "color": BLUE_DARK, "values": [item["avg_latency_ms"] for item in perf_scenarios]},
            {"name": "p95 latency", "color": ROSE, "values": [item["p95_latency_ms"] for item in perf_scenarios]},
        ],
    )
    (OUTPUT_DIR / "performance-latency.svg").write_text(perf_svg, encoding="utf-8")

    tuning_points: list[dict[str, Any]] = []
    group_color = {"screening": BLUE, "follow_up": TEAL, "top_k": AMBER}
    for section_name in ("screening", "follow_up"):
        for row in tuning[section_name]["ranked"]:
            tuning_points.append(
                {
                    "label": row["config"]["name"],
                    "x": row["avg_latency_ms"],
                    "y": row["answerable_accuracy"],
                    "color": group_color[section_name],
                    "group": "Screening" if section_name == "screening" else "Follow-up",
                }
            )
    for row in topk_rows:
        tuning_points.append(
            {
                "label": row["name"],
                "x": row["avg_latency_ms"],
                "y": row["answerable_accuracy"],
                "color": group_color["top_k"],
                "group": "top-k comparison",
            }
        )
    tuning_svg = draw_scatter_chart(
        title="Tuning experiment trade-offs",
        subtitle="Prompt, chunking, and top-k experiments plotted against answerable accuracy and latency",
        points=tuning_points,
    )
    (OUTPUT_DIR / "tuning-tradeoff.svg").write_text(tuning_svg, encoding="utf-8")

    topk_labels = [row["name"] for row in topk_rows]
    topk_svg = draw_horizontal_multi_bar_chart(
        title="top-k comparison",
        subtitle="Accuracy/latency balance inside the same prompt/chunking family",
        labels=topk_labels,
        series=[
            {"name": "Accuracy x100", "color": GREEN, "values": [row["answerable_accuracy"] * 100 for row in topk_rows]},
            {"name": "Average latency (ms)", "color": VIOLET, "values": [row["avg_latency_ms"] for row in topk_rows]},
        ],
    )
    (OUTPUT_DIR / "topk-comparison.svg").write_text(topk_svg, encoding="utf-8")

    hybrid_svg = draw_horizontal_multi_bar_chart(
        title="Hybrid retrieval and refusal experiments",
        subtitle="Retrieval variants and refusal-threshold variants compared side by side",
        labels=[row["retrieval"]["name"] for row in hybrid["hybrid_ranked"]] + [row["threshold"]["name"] for row in hybrid["threshold_ranked"]],
        series=[
            {
                "name": "Positive accuracy x100",
                "color": BLUE,
                "values": [row["positive_accuracy"] * 100 for row in hybrid["hybrid_ranked"]]
                + [row["positive_accuracy"] * 100 for row in hybrid["threshold_ranked"]],
            },
            {
                "name": "Negative abstain x100",
                "color": RED,
                "values": [row["negative_abstain_rate"] * 100 for row in hybrid["hybrid_ranked"]]
                + [row["negative_abstain_rate"] * 100 for row in hybrid["threshold_ranked"]],
            },
        ],
        unit_suffix="",
    )
    (OUTPUT_DIR / "hybrid-guard.svg").write_text(hybrid_svg, encoding="utf-8")

    # HTML summary
    html_output = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <title>Paper Radar experiment summary</title>
  <style>
    body{{font-family:'Segoe UI','Malgun Gothic',sans-serif;background:#f4f7fb;color:#10233a;margin:0;padding:28px;}}
    h1{{margin:0 0 10px;font-size:32px;}}
    p.lead{{margin:0 0 22px;color:#5e748d;}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-bottom:24px;}}
    .card{{background:white;border:1px solid #d7e1ea;border-radius:18px;padding:18px 20px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .card .label{{font-size:13px;font-weight:700;color:#5e748d;margin-bottom:8px;}}
    .card .value{{font-size:28px;font-weight:800;}}
    .card .hint{{font-size:12px;color:#6d7f93;margin-top:8px;line-height:1.45;}}
    .plot{{background:white;border:1px solid #d7e1ea;border-radius:20px;padding:18px;margin-bottom:24px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .plot img{{width:100%;height:auto;display:block;}}
    .table-block{{background:white;border:1px solid #d7e1ea;border-radius:20px;padding:20px;margin-bottom:24px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .note{{margin:0 0 14px;color:#5e748d;font-size:13px;line-height:1.55;}}
    table{{width:100%;border-collapse:collapse;font-size:14px;}}
    th,td{{padding:10px 12px;border-bottom:1px solid #ebf0f5;text-align:left;}}
    th{{background:#f8fafc;font-size:13px;color:#5e748d;}}
    .footer{{color:#5e748d;font-size:12px;margin-top:18px;}}
  </style>
</head>
<body>
  <h1>Paper Radar experiment summary</h1>
  <p class="lead">Judge-based quality evaluation, real response latency, prompt/chunking tuning, and hybrid retrieval/refusal experiments in one report.</p>

  <section class="cards">
    <div class="card"><div class="label">Judge composite score</div><div class="value">{fmt_pct(judge_overall['composite_score'])}</div><div class="hint">Composite score across all 330 questions</div></div>
    <div class="card"><div class="label">Overall pass rate</div><div class="value">{fmt_pct(judge_overall['pass_rate'])}</div><div class="hint">Share of questions marked P1 by the judge</div></div>
    <div class="card"><div class="label">Unsupported claim rate</div><div class="value">{fmt_pct(judge_overall['unsupported_claim_rate'])}</div><div class="hint">Derived as 1 - grounding quality</div></div>
    <div class="card"><div class="label">Citation usage</div><div class="value">{fmt_pct(judge_overall['citation_usage_rate'])}</div><div class="hint">Answers containing explicit inline citations like [1]</div></div>
    <div class="card"><div class="label">Client p95 latency</div><div class="value">{fmt_ms(perf['client_summary']['p95_latency_ms'])}</div><div class="hint">Real user-facing latency bottleneck</div></div>
    <div class="card"><div class="label">Concurrency slowdown</div><div class="value">{perf['api_summary'].get('concurrency_slowdown_ratio', 0):.2f}x</div><div class="hint">Concurrent-request latency ÷ single-request latency</div></div>
  </section>

  <section class="plot"><img src="judge-quality.svg" alt="Judge quality chart" /></section>
  <section class="plot"><img src="performance-latency.svg" alt="Performance latency chart" /></section>
  <section class="plot"><img src="tuning-tradeoff.svg" alt="Tuning tradeoff chart" /></section>
  <section class="plot"><img src="topk-comparison.svg" alt="Top-k comparison chart" /></section>
  <section class="plot"><img src="hybrid-guard.svg" alt="Hybrid guard chart" /></section>

  {build_tables_html(judge, perf, tuning, topk_rows, hybrid)}

  <p class="footer">Generated from local experiment reports / Output directory: {esc(str(OUTPUT_DIR))}</p>
</body>
</html>
"""
    html_output = html_output.replace(
        '</section>\n\n  <section class="plot"><img src="judge-quality.svg" alt="Judge quality chart" /></section>',
        (
            '    <div class="card"><div class="label">Avg RAG tokens</div><div class="value">'
            f'{esc(token_card_value)}</div><div class="hint">{esc(token_card_hint)}</div></div>\n'
            '  </section>\n\n  <section class="plot"><img src="judge-quality.svg" alt="Judge quality chart" /></section>'
        ),
        1,
    )
    (OUTPUT_DIR / "experiment-visual-summary.html").write_text(html_output, encoding="utf-8")

    markdown_output = "\n".join(
        [
            "# Paper Radar experiment summary",
            "",
            f"- Judge composite score: `{fmt_pct(judge_overall['composite_score'])}`",
            f"- Overall pass rate: `{fmt_pct(judge_overall['pass_rate'])}`",
            f"- Unsupported claim rate: `{fmt_pct(judge_overall['unsupported_claim_rate'])}`",
            f"- Citation usage: `{fmt_pct(judge_overall['citation_usage_rate'])}`",
            f"- Client p95 latency: `{fmt_ms(perf['client_summary']['p95_latency_ms'])}`",
            f"- Concurrency slowdown: `{perf['api_summary'].get('concurrency_slowdown_ratio', 0):.2f}x`",
            f"- Avg RAG total tokens: `{token_card_value}`",
            f"- RAG requests with token logs: `{fmt_int(token_requests)}`",
            f"- Best hybrid retrieval: `{hybrid['hybrid_ranked'][0]['retrieval']['name']}`",
            f"- Best refusal threshold: `{hybrid['threshold_ranked'][0]['threshold']['name']}`",
            "",
            "## Output files",
            f"- `{OUTPUT_DIR / 'judge-quality.svg'}`",
            f"- `{OUTPUT_DIR / 'performance-latency.svg'}`",
            f"- `{OUTPUT_DIR / 'tuning-tradeoff.svg'}`",
            f"- `{OUTPUT_DIR / 'topk-comparison.svg'}`",
            f"- `{OUTPUT_DIR / 'hybrid-guard.svg'}`",
            f"- `{OUTPUT_DIR / 'experiment-visual-summary.html'}`",
            "",
            "## Key takeaways",
            f"- Judge quality is strongest on `summary_core` and weakest on `related_but_irrelevant`.",
            f"- `Unsupported claim rate` is derived from judge grounding as `1 - grounding_quality`.",
            f"- `Citation usage` is counted from explicit inline citations in the answer text.",
            f"- Real latency bottlenecks are concentrated in `RAG queries` and `concurrent requests`.",
            f"- Tuning favored the default chunking setup `(1400/220)` with `top_k=8`.",
            f"- In the A/B retrieval experiment, `hybrid_strong` beat the dense baseline, while stronger refusal thresholds caused over-refusal.",
            "",
        ]
    )
    (OUTPUT_DIR / "experiment-visual-summary.md").write_text(markdown_output, encoding="utf-8")

    summary = {
        "judge_composite_score": judge_overall["composite_score"],
        "judge_pass_rate": judge_overall["pass_rate"],
        "unsupported_claim_rate": judge_overall["unsupported_claim_rate"],
        "citation_usage_rate": judge_overall["citation_usage_rate"],
        "performance_p95_ms": perf["client_summary"]["p95_latency_ms"],
        "concurrency_slowdown_ratio": perf["api_summary"].get("concurrency_slowdown_ratio"),
        "rag_token_usage": {
            "requests_with_usage": token_requests,
            "prompt_tokens_avg": token_usage.get("prompt_tokens_avg", 0.0),
            "completion_tokens_avg": token_usage.get("completion_tokens_avg", 0.0),
            "total_tokens_avg": token_usage.get("total_tokens_avg", 0.0),
            "prompt_tokens_total": token_usage.get("prompt_tokens_total", 0),
            "completion_tokens_total": token_usage.get("completion_tokens_total", 0),
            "total_tokens_total": token_usage.get("total_tokens_total", 0),
        },
        "best_hybrid_retrieval": hybrid["hybrid_ranked"][0]["retrieval"]["name"],
        "best_threshold": hybrid["threshold_ranked"][0]["threshold"]["name"],
        "visual_outputs": [
            str(OUTPUT_DIR / "judge-quality.svg"),
            str(OUTPUT_DIR / "performance-latency.svg"),
            str(OUTPUT_DIR / "tuning-tradeoff.svg"),
            str(OUTPUT_DIR / "topk-comparison.svg"),
            str(OUTPUT_DIR / "hybrid-guard.svg"),
            str(OUTPUT_DIR / "experiment-visual-summary.html"),
        ],
    }
    (OUTPUT_DIR / "experiment-visual-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    summary = generate_visualizations()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
