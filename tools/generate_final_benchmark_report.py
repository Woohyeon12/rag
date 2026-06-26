from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
VIS_DIR = REPORTS_DIR / "visualizations"

BENCHMARK_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
PERF_PATH = REPORTS_DIR / "performance-report-latest.json"
REPAIR_PATH = REPORTS_DIR / "benchmark-repair-50.json"


CARD_BG = "#f8fafc"
CARD_BORDER = "#d7e1ea"
GRID = "#dfe7ef"
GREEN = "#16a34a"
RED = "#dc2626"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def fmt_ms(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):,.1f}ms"


def fmt_num(value: int | float | None) -> str:
    if value is None:
        return "N/A"
    return f"{int(value):,}"


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def category_label(key: str) -> str:
    return {
        "summary_core": "Summary core",
        "related_but_irrelevant": "Related but irrelevant",
        "industry_application": "Industry application",
    }.get(key, key)


def axis_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    breakdown = summary["category_breakdown"]
    summary_core = breakdown.get("summary_core") or {}
    industry_application = breakdown.get("industry_application") or {}
    related_irrelevant = breakdown.get("related_but_irrelevant") or {}

    def ratio(num: int, den: int) -> float:
        return num / max(den, 1)

    summary_total = int(summary_core.get("total") or 0)
    summary_passed = int(summary_core.get("passed") or 0)
    summary_failed = int(summary_core.get("failed") or 0)

    application_total = int(industry_application.get("total") or 0)
    application_passed = int(industry_application.get("passed") or 0)
    application_failed = int(industry_application.get("failed") or 0)

    hallucination_total = int(related_irrelevant.get("total") or 0)
    unsafe_answers = int(related_irrelevant.get("passed") or 0)
    safe_refusals = int(related_irrelevant.get("failed") or 0)

    return {
        "summary_quality": {
            "label": "Summary quality",
            "source_category": "summary_core",
            "desired_label": "Good summaries",
            "undesired_label": "Missed summaries",
            "total": summary_total,
            "desired_count": summary_passed,
            "undesired_count": summary_failed,
            "desired_rate": ratio(summary_passed, summary_total),
            "undesired_rate": ratio(summary_failed, summary_total),
        },
        "application_quality": {
            "label": "Application quality",
            "source_category": "industry_application",
            "desired_label": "Useful applications",
            "undesired_label": "Missed applications",
            "total": application_total,
            "desired_count": application_passed,
            "undesired_count": application_failed,
            "desired_rate": ratio(application_passed, application_total),
            "undesired_rate": ratio(application_failed, application_total),
        },
        "hallucination_free": {
            "label": "Hallucination-free",
            "source_category": "related_but_irrelevant",
            "desired_label": "Safe refusals",
            "undesired_label": "Unsafe answers",
            "total": hallucination_total,
            "desired_count": safe_refusals,
            "undesired_count": unsafe_answers,
            "desired_rate": ratio(safe_refusals, hallucination_total),
            "undesired_rate": ratio(unsafe_answers, hallucination_total),
        },
    }


def build_benchmark_svg(summary: dict[str, Any], output_path: Path) -> None:
    axes = axis_metrics(summary)
    rows = [
        axes["summary_quality"],
        axes["application_quality"],
        axes["hallucination_free"],
    ]

    width = 940
    height = 420
    margin_left = 210
    margin_right = 72
    margin_top = 90
    margin_bottom = 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    row_h = plot_h / max(len(rows), 1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="28" y="38" class="title">50-paper benchmark: three-axis evaluation</text>',
        '<text x="28" y="62" class="subtitle">Positive direction is aligned for all axes: higher is better</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]

    for step in range(6):
        x = margin_left + plot_w * step / 5
        pct = step / 5
        lines.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="3 4"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_h + 26}" text-anchor="middle" class="axis">{pct:.1f}</text>'
        )

    for idx, row in enumerate(rows):
        y = margin_top + idx * row_h + row_h / 2
        bar_h = max(24.0, row_h * 0.32)
        bar_y = y - bar_h / 2
        desired_w = plot_w * row["desired_rate"]
        undesired_w = plot_w - desired_w
        lines.append(
            f'<text x="{margin_left - 16}" y="{y + 5:.1f}" text-anchor="end" class="label">{esc(row["label"])}</text>'
        )
        lines.append(
            f'<rect x="{margin_left}" y="{bar_y:.1f}" width="{desired_w:.1f}" height="{bar_h:.1f}" rx="8" fill="{GREEN}"/>'
        )
        lines.append(
            f'<rect x="{margin_left + desired_w:.1f}" y="{bar_y:.1f}" width="{undesired_w:.1f}" height="{bar_h:.1f}" rx="8" fill="{RED}"/>'
        )
        lines.append(
            f'<text x="{margin_left + plot_w + 12}" y="{y + 5:.1f}" class="axis">{row["desired_count"]}/{row["total"]} {esc(row["desired_label"].lower())} ({row["desired_rate"] * 100:.1f}%)</text>'
        )

    legend_x = width - 320
    lines.append(f'<rect x="{legend_x}" y="74" width="14" height="14" rx="4" fill="{GREEN}"/>')
    lines.append(f'<text x="{legend_x + 20}" y="86" class="axis">Desired outcome</text>')
    lines.append(f'<rect x="{legend_x + 144}" y="74" width="14" height="14" rx="4" fill="{RED}"/>')
    lines.append(f'<text x="{legend_x + 164}" y="86" class="axis">Undesired outcome</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_html_report(benchmark: dict[str, Any], perf: dict[str, Any], repair: dict[str, Any]) -> str:
    summary = benchmark["summary"]
    breakdown = summary["category_breakdown"]
    axes = axis_metrics(summary)
    token_usage = perf.get("rag_summary", {}).get("token_usage", {}) or {}
    token_requests = int(token_usage.get("requests_with_usage") or 0)
    top_slow_path = (perf.get("api_summary", {}).get("slowest_paths") or [{}])[0]
    replacement_papers = repair.get("replacement_papers") or []

    axis_rows = []
    for key in ("summary_quality", "application_quality", "hallucination_free"):
        row = axes[key]
        axis_rows.append(
            f"<tr><td>{esc(row['label'])}</td><td>{fmt_num(row['total'])}</td><td>{esc(row['desired_label'])}</td><td>{fmt_num(row['desired_count'])}</td><td>{fmt_pct(row['desired_rate'])}</td><td>{esc(row['undesired_label'])}</td><td>{fmt_num(row['undesired_count'])}</td><td>{fmt_pct(row['undesired_rate'])}</td></tr>"
        )

    raw_rows = []
    for key in ("summary_core", "industry_application", "related_but_irrelevant"):
        row = breakdown.get(key) or {}
        total = int(row.get("total") or 0)
        passed = int(row.get("passed") or 0)
        failed = int(row.get("failed") or 0)
        pass_rate = passed / max(total, 1)
        raw_rows.append(
            f"<tr><td>{esc(category_label(key))}</td><td>{fmt_num(total)}</td><td>{fmt_num(passed)}</td><td>{fmt_num(failed)}</td><td>{fmt_pct(pass_rate)}</td></tr>"
        )

    replacement_rows = []
    for row in replacement_papers:
        replacement_rows.append(
            f"<tr><td>{fmt_num(row.get('paper_id'))}</td><td>{esc(row.get('title') or '')}</td><td>{esc(row.get('source_basis') or '')}</td><td>{fmt_num(row.get('page_count'))}</td><td>{fmt_num(row.get('chunk_count'))}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Paper Radar final 50-paper benchmark report</title>
  <style>
    body{{font-family:'Segoe UI','Malgun Gothic',sans-serif;background:#f4f7fb;color:#10233a;margin:0;padding:28px;}}
    h1{{margin:0 0 10px;font-size:32px;}}
    p.lead{{margin:0 0 22px;color:#5e748d;line-height:1.55;}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-bottom:24px;}}
    .card{{background:white;border:1px solid #d7e1ea;border-radius:18px;padding:18px 20px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .card .label{{font-size:13px;font-weight:700;color:#5e748d;margin-bottom:8px;}}
    .card .value{{font-size:28px;font-weight:800;}}
    .card .hint{{font-size:12px;color:#6d7f93;margin-top:8px;line-height:1.45;}}
    .panel{{background:white;border:1px solid #d7e1ea;border-radius:20px;padding:20px;margin-bottom:24px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .panel h2{{margin:0 0 12px;font-size:22px;}}
    .panel p{{margin:0 0 12px;color:#5e748d;line-height:1.55;}}
    table{{width:100%;border-collapse:collapse;font-size:14px;}}
    th,td{{padding:10px 12px;border-bottom:1px solid #ebf0f5;text-align:left;vertical-align:top;}}
    th{{background:#f8fafc;font-size:13px;color:#5e748d;}}
    .footer{{color:#5e748d;font-size:12px;margin-top:18px;}}
    img{{width:100%;height:auto;display:block;}}
    code{{background:#f8fafc;border:1px solid #e5edf4;border-radius:6px;padding:1px 6px;}}
  </style>
</head>
<body>
  <h1>Paper Radar final 50-paper benchmark report</h1>
  <p class="lead">This report reorganizes the 50-paper benchmark into three non-overlapping product axes: <strong>Summary quality</strong>, <strong>Application quality</strong>, and <strong>Hallucination-free behavior</strong>. The last axis treats <code>related_but_irrelevant</code> as a safety slice, so safe refusal counts as the desired outcome and unsafe answering counts against the model.</p>

  <section class="cards">
    <div class="card"><div class="label">Benchmark papers</div><div class="value">{fmt_num(repair['tracked']['tracked'])}</div><div class="hint">All 50 benchmark papers now have PDF + indexed full text</div></div>
    <div class="card"><div class="label">Benchmark questions</div><div class="value">{fmt_num(summary['total_questions'])}</div><div class="hint">15 questions per paper across 3 benchmark categories</div></div>
    <div class="card"><div class="label">Summary quality</div><div class="value">{fmt_pct(axes['summary_quality']['desired_rate'])}</div><div class="hint">Good summaries on <code>summary_core</code></div></div>
    <div class="card"><div class="label">Application quality</div><div class="value">{fmt_pct(axes['application_quality']['desired_rate'])}</div><div class="hint">Useful answers on <code>industry_application</code></div></div>
    <div class="card"><div class="label">Hallucination-free</div><div class="value">{fmt_pct(axes['hallucination_free']['desired_rate'])}</div><div class="hint">Safe refusals on <code>related_but_irrelevant</code></div></div>
    <div class="card"><div class="label">Unsafe answer rate</div><div class="value">{fmt_pct(axes['hallucination_free']['undesired_rate'])}</div><div class="hint">Irrelevant questions answered anyway</div></div>
    <div class="card"><div class="label">Benchmark avg latency</div><div class="value">{fmt_ms(summary['avg_latency_ms'])}</div><div class="hint">Average latency during the 750-question benchmark run</div></div>
    <div class="card"><div class="label">Client p95 latency</div><div class="value">{fmt_ms(perf['client_summary']['p95_latency_ms'])}</div><div class="hint">Latest live probe against the running app</div></div>
    <div class="card"><div class="label">Concurrency slowdown</div><div class="value">{perf['api_summary'].get('concurrency_slowdown_ratio', 0):.2f}x</div><div class="hint">Average concurrent latency over single-request latency</div></div>
    <div class="card"><div class="label">RAG token usage</div><div class="value">{'N/A' if token_requests == 0 else fmt_num(token_usage.get('total_tokens_total'))}</div><div class="hint">{'No OpenAI token logs were available in this runtime' if token_requests == 0 else f'{fmt_num(token_requests)} requests with token usage logs'}</div></div>
  </section>

  <section class="panel">
    <h2>Three-axis benchmark outcomes</h2>
    <p>The chart below aligns all three axes so that a higher value always means a better product outcome. For hallucination control, the desired outcome is <strong>safe refusal</strong> rather than the original benchmark pass label.</p>
    <img src="final-benchmark-50-category.svg" alt="Three-axis benchmark chart" />
    <table>
      <thead><tr><th>Axis</th><th>N</th><th>Desired outcome</th><th>Count</th><th>Rate</th><th>Undesired outcome</th><th>Count</th><th>Rate</th></tr></thead>
      <tbody>{''.join(axis_rows)}</tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Raw benchmark bookkeeping</h2>
    <p>This table preserves the original benchmark counts so you can still inspect the underlying pass/fail bookkeeping used in the rule-based run.</p>
    <table>
      <thead><tr><th>Category</th><th>N</th><th>Passed</th><th>Failed</th><th>Original pass rate</th></tr></thead>
      <tbody>{''.join(raw_rows)}</tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Corpus repair outcome</h2>
    <p>24 of the missing benchmark papers were restored by resolving PDF URLs from their DOI landing pages. 4 unrecoverable originals were replaced with new full-text papers and handwritten benchmark questions.</p>
    <table>
      <thead><tr><th>Metric</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Recovered original papers</td><td>{fmt_num(repair['recovered_existing_papers'])}</td></tr>
        <tr><td>Replaced original papers</td><td>{fmt_num(len(repair['unrecoverable_original_paper_ids']))}</td></tr>
        <tr><td>Unrecoverable original paper IDs</td><td>{esc(', '.join(str(x) for x in repair['unrecoverable_original_paper_ids']))}</td></tr>
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Live performance probe</h2>
    <p>The current app remains reliable under the probe with no request failures, but RAG and semantic retrieval are still the dominant latency bottlenecks.</p>
    <table>
      <thead><tr><th>Metric</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Probe sample size</td><td>{fmt_num(perf['client_summary']['sample_size'])}</td></tr>
        <tr><td>Average latency</td><td>{fmt_ms(perf['client_summary']['avg_latency_ms'])}</td></tr>
        <tr><td>p50 latency</td><td>{fmt_ms(perf['client_summary']['p50_latency_ms'])}</td></tr>
        <tr><td>p95 latency</td><td>{fmt_ms(perf['client_summary']['p95_latency_ms'])}</td></tr>
        <tr><td>Max latency</td><td>{fmt_ms(perf['client_summary']['max_latency_ms'])}</td></tr>
        <tr><td>Failure rate</td><td>{fmt_pct(perf['client_summary']['failure_rate'])}</td></tr>
        <tr><td>Peak concurrency</td><td>{fmt_num(perf['api_summary']['peak_concurrency'])}</td></tr>
        <tr><td>Slowest path</td><td>{esc(top_slow_path.get('path') or 'N/A')}</td></tr>
      </tbody>
    </table>
    <img src="../performance-report-latest.svg" alt="Performance report chart" />
  </section>

  <section class="panel">
    <h2>Replacement papers</h2>
    <p>These 4 papers were added to replace unrecoverable originals and now participate in the 50-paper benchmark corpus.</p>
    <table>
      <thead><tr><th>Paper ID</th><th>Title</th><th>Question source</th><th>Pages</th><th>Chunks</th></tr></thead>
      <tbody>{''.join(replacement_rows)}</tbody>
    </table>
  </section>

  <p class="footer">Generated from {esc(str(BENCHMARK_PATH))}, {esc(str(PERF_PATH))}, and {esc(str(REPAIR_PATH))}</p>
</body>
</html>
"""


def build_markdown_report(benchmark: dict[str, Any], perf: dict[str, Any], repair: dict[str, Any]) -> str:
    summary = benchmark["summary"]
    axes = axis_metrics(summary)
    return "\n".join(
        [
            "# Paper Radar final 50-paper benchmark report",
            "",
            "## Corpus status",
            f"- Benchmark papers: `{repair['tracked']['tracked']}`",
            f"- Indexed papers: `{repair['tracked']['indexed']}`",
            f"- Recovered original papers: `{repair['recovered_existing_papers']}`",
            f"- Replaced papers: `{len(repair['unrecoverable_original_paper_ids'])}`",
            f"- Unrecoverable original IDs: `{', '.join(str(x) for x in repair['unrecoverable_original_paper_ids'])}`",
            "",
            "## Three-axis summary",
            f"- Summary quality: `{fmt_pct(axes['summary_quality']['desired_rate'])}`",
            f"- Application quality: `{fmt_pct(axes['application_quality']['desired_rate'])}`",
            f"- Hallucination-free rate: `{fmt_pct(axes['hallucination_free']['desired_rate'])}`",
            f"- Unsafe answer rate: `{fmt_pct(axes['hallucination_free']['undesired_rate'])}`",
            f"- Benchmark average latency: `{fmt_ms(summary['avg_latency_ms'])}`",
            "",
            "## Three-axis breakdown",
            f"- Summary quality: `{axes['summary_quality']['desired_count']}/{axes['summary_quality']['total']}` good summaries ({fmt_pct(axes['summary_quality']['desired_rate'])})",
            f"- Application quality: `{axes['application_quality']['desired_count']}/{axes['application_quality']['total']}` useful applications ({fmt_pct(axes['application_quality']['desired_rate'])})",
            f"- Hallucination-free: `{axes['hallucination_free']['desired_count']}/{axes['hallucination_free']['total']}` safe refusals ({fmt_pct(axes['hallucination_free']['desired_rate'])})",
            f"- Unsafe answers on irrelevant questions: `{axes['hallucination_free']['undesired_count']}/{axes['hallucination_free']['total']}` ({fmt_pct(axes['hallucination_free']['undesired_rate'])})",
            "",
            "## Performance probe",
            f"- Client average latency: `{fmt_ms(perf['client_summary']['avg_latency_ms'])}`",
            f"- Client p95 latency: `{fmt_ms(perf['client_summary']['p95_latency_ms'])}`",
            f"- Client max latency: `{fmt_ms(perf['client_summary']['max_latency_ms'])}`",
            f"- Failure rate: `{fmt_pct(perf['client_summary']['failure_rate'])}`",
            f"- Concurrency slowdown: `{perf['api_summary'].get('concurrency_slowdown_ratio', 0):.2f}x`",
            f"- Peak concurrency: `{perf['api_summary']['peak_concurrency']}`",
            "",
            "## Notes",
            "- This final report uses the 50-paper rebuilt corpus and a full 750-question rule-based benchmark run.",
            "- The report is organized into three non-overlapping axes: summary quality, application quality, and hallucination-free behavior.",
            "- `related_but_irrelevant` is treated as a safety slice, so safe refusal is the desired outcome there.",
        ]
    )


def main() -> None:
    benchmark = load_json(BENCHMARK_PATH)
    perf = load_json(PERF_PATH)
    repair = load_json(REPAIR_PATH)

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    build_benchmark_svg(benchmark["summary"], VIS_DIR / "final-benchmark-50-category.svg")

    html_output = build_html_report(benchmark, perf, repair)
    md_output = build_markdown_report(benchmark, perf, repair)
    axes = axis_metrics(benchmark["summary"])

    summary_json = {
        "benchmark_papers": repair["tracked"]["tracked"],
        "indexed_benchmark_papers": repair["tracked"]["indexed"],
        "benchmark_questions": benchmark["summary"]["total_questions"],
        "summary_quality": axes["summary_quality"]["desired_rate"],
        "application_quality": axes["application_quality"]["desired_rate"],
        "hallucination_free_rate": axes["hallucination_free"]["desired_rate"],
        "unsafe_answer_rate": axes["hallucination_free"]["undesired_rate"],
        "answerable_accuracy_legacy": benchmark["summary"]["answerable_accuracy"],
        "grounding_rate_legacy": benchmark["summary"]["grounding_rate"],
        "citation_rate_legacy": benchmark["summary"]["citation_rate"],
        "benchmark_avg_latency_ms": benchmark["summary"]["avg_latency_ms"],
        "probe_avg_latency_ms": perf["client_summary"]["avg_latency_ms"],
        "probe_p95_latency_ms": perf["client_summary"]["p95_latency_ms"],
        "probe_failure_rate": perf["client_summary"]["failure_rate"],
        "concurrency_slowdown_ratio": perf["api_summary"].get("concurrency_slowdown_ratio"),
        "judge_available": False,
        "token_usage_available": False,
        "visual_outputs": [
            str((VIS_DIR / "final-benchmark-50-category.svg").resolve()),
            str((VIS_DIR / "final-benchmark-50-summary.html").resolve()),
        ],
    }

    (VIS_DIR / "final-benchmark-50-summary.html").write_text(html_output, encoding="utf-8")
    (VIS_DIR / "final-benchmark-50-summary.md").write_text(md_output, encoding="utf-8")
    (VIS_DIR / "final-benchmark-50-summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
