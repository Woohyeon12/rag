from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
VIS_DIR = REPORTS_DIR / "visualizations"

BASELINE_PATH = REPORTS_DIR / "benchmark-run-50-latest.json"
EXP2_PATH = REPORTS_DIR / "exp2-similarity-prompt-033-summary.json"
EXP3_PATH = REPORTS_DIR / "exp3-cached-band-025-033-summary.json"

CARD_BG = "#f8fafc"
CARD_BORDER = "#d7e1ea"
GRID = "#dfe7ef"
TEXT = "#10233a"
MUTED = "#5e748d"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
TEAL = "#0f766e"
GREEN = "#16a34a"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def fmt_ms(value: float | int) -> str:
    return f"{float(value):,.1f}ms"


def fmt_chart_value(label: str, value: float) -> str:
    if label == "Answerable accuracy":
        return f"{value:.3f}"
    return f"{value:.1f}"


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def extract_metrics(label: str, payload: dict[str, Any], source_key: str) -> dict[str, Any]:
    block = payload[source_key]
    categories = block["category_breakdown"]
    summary_core = categories["summary_core"]
    industry = categories["industry_application"]
    related = categories["related_but_irrelevant"]

    return {
        "label": label,
        "answerable_accuracy": block["answerable_accuracy"],
        "summary_quality": summary_core["passed"] / max(summary_core["total"], 1),
        "application_quality": industry["passed"] / max(industry["total"], 1),
        "hallucination_free": related["failed"] / max(related["total"], 1),
        "unsafe_answer_rate": related["passed"] / max(related["total"], 1),
        "avg_latency_ms": block.get("avg_latency_ms"),
    }


def write_three_axis_svg(experiments: list[dict[str, Any]], output_path: Path) -> None:
    width = 980
    height = 460
    margin_left = 120
    margin_right = 60
    margin_top = 90
    margin_bottom = 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    categories = [
        ("Summary quality", "summary_quality"),
        ("Application quality", "application_quality"),
        ("Hallucination-free", "hallucination_free"),
    ]
    colors = [BLUE, VIOLET, TEAL]
    group_w = plot_w / len(categories)
    bar_w = min(70, group_w * 0.18)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:600 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="28" y="38" class="title">EXP1 vs EXP2 vs EXP3: three-axis quality comparison</text>',
        '<text x="28" y="62" class="subtitle">Higher is better on summary quality, application quality, and hallucination-free rate</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]

    for step in range(6):
        pct = step / 5
        y = margin_top + plot_h - plot_h * pct
        lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-dasharray="3 4"/>'
        )
        lines.append(f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" class="axis">{pct:.1f}</text>')

    for idx, (label, key) in enumerate(categories):
        gx = margin_left + idx * group_w + group_w / 2
        total_bar_w = len(experiments) * bar_w + (len(experiments) - 1) * 10
        start_x = gx - total_bar_w / 2
        for exp_idx, exp in enumerate(experiments):
            value = exp[key]
            h = plot_h * value
            x = start_x + exp_idx * (bar_w + 10)
            y = margin_top + plot_h - h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="8" fill="{colors[exp_idx]}"/>')
            lines.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="axis">{value*100:.1f}%</text>')
        lines.append(f'<text x="{gx:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" class="label">{esc(label)}</text>')

    legend_x = width - 310
    for idx, exp in enumerate(experiments):
        lx = legend_x + idx * 100
        lines.append(f'<rect x="{lx}" y="74" width="14" height="14" rx="4" fill="{colors[idx]}"/>')
        lines.append(f'<text x="{lx + 20}" y="86" class="axis">{esc(exp["label"])}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_tradeoff_svg(experiments: list[dict[str, Any]], output_path: Path) -> None:
    width = 980
    height = 500
    margin_left = 210
    margin_right = 60
    margin_top = 90
    margin_bottom = 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    rows = [
        ("Answerable accuracy", "answerable_accuracy", "higher"),
        ("Unsafe answer rate", "unsafe_answer_rate", "lower"),
        ("Avg latency (sec)", "avg_latency_ms", "lower"),
    ]
    colors = [BLUE, VIOLET, TEAL]
    normalized_rows: list[tuple[str, list[float], str]] = []
    for label, key, target in rows:
        values: list[float] = []
        for exp in experiments:
            value = exp[key]
            if key == "avg_latency_ms":
                value = value / 1000.0
            values.append(float(value))
        normalized_rows.append((label, values, target))
    max_value = max(max(values) for _, values, _ in normalized_rows)
    row_h = plot_h / len(normalized_rows)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        ".title{font:700 24px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".subtitle{font:600 14px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        ".label{font:600 13px 'Segoe UI','Malgun Gothic',sans-serif;fill:#10233a;}",
        ".axis{font:12px 'Segoe UI','Malgun Gothic',sans-serif;fill:#5e748d;}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="28" y="38" class="title">EXP1 vs EXP2 vs EXP3: trade-off comparison</text>',
        '<text x="28" y="62" class="subtitle">Unsafe answer rate and latency should go down; answerable accuracy should stay high</text>',
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" rx="18" fill="{CARD_BG}" stroke="{CARD_BORDER}"/>',
    ]

    for step in range(6):
        value = max_value * step / 5
        x = margin_left + plot_w * step / 5
        lines.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="{GRID}" stroke-dasharray="3 4"/>'
        )
        lines.append(f'<text x="{x:.1f}" y="{margin_top + plot_h + 26}" text-anchor="middle" class="axis">{value:.1f}</text>')

    for idx, (label, values, target) in enumerate(normalized_rows):
        y = margin_top + idx * row_h + row_h / 2
        bar_h = max(18.0, row_h * 0.18)
        total_h = len(experiments) * bar_h + (len(experiments) - 1) * 6
        start_y = y - total_h / 2
        lines.append(f'<text x="{margin_left - 16}" y="{y + 4:.1f}" text-anchor="end" class="label">{esc(label)}</text>')
        for exp_idx, value in enumerate(values):
            by = start_y + exp_idx * (bar_h + 6)
            bw = plot_w * (value / max_value)
            lines.append(f'<rect x="{margin_left}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="8" fill="{colors[exp_idx]}"/>')
            lines.append(f'<text x="{margin_left + bw + 8:.1f}" y="{by + bar_h/2 + 4:.1f}" class="axis">{fmt_chart_value(label, value)}</text>')
        lines.append(f'<text x="{margin_left + plot_w + 12}" y="{y + 4:.1f}" class="axis">Target: {target}</text>')

    legend_x = width - 310
    for idx, exp in enumerate(experiments):
        lx = legend_x + idx * 100
        lines.append(f'<rect x="{lx}" y="74" width="14" height="14" rx="4" fill="{colors[idx]}"/>')
        lines.append(f'<text x="{lx + 20}" y="86" class="axis">{esc(exp["label"])}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_html(experiments: list[dict[str, Any]]) -> str:
    exp1, exp2, exp3 = experiments
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>EXP1 vs EXP2 vs EXP3 comparison</title>
  <style>
    body{{font-family:'Segoe UI','Malgun Gothic',sans-serif;background:#f4f7fb;color:{TEXT};margin:0;padding:28px;}}
    h1{{margin:0 0 10px;font-size:32px;}}
    p.lead{{margin:0 0 22px;color:{MUTED};line-height:1.55;}}
    .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-bottom:24px;}}
    .card{{background:white;border:1px solid {CARD_BORDER};border-radius:18px;padding:18px 20px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .card .label{{font-size:13px;font-weight:700;color:{MUTED};margin-bottom:8px;}}
    .card .value{{font-size:28px;font-weight:800;}}
    .card .hint{{font-size:12px;color:#6d7f93;margin-top:8px;line-height:1.45;}}
    .panel{{background:white;border:1px solid {CARD_BORDER};border-radius:20px;padding:20px;margin-bottom:24px;box-shadow:0 6px 18px rgba(16,35,58,0.05);}}
    .panel h2{{margin:0 0 12px;font-size:22px;}}
    .panel p{{margin:0 0 12px;color:{MUTED};line-height:1.55;}}
    table{{width:100%;border-collapse:collapse;font-size:14px;}}
    th,td{{padding:10px 12px;border-bottom:1px solid #ebf0f5;text-align:left;vertical-align:top;}}
    th{{background:#f8fafc;font-size:13px;color:{MUTED};}}
    img{{width:100%;height:auto;display:block;}}
  </style>
</head>
<body>
  <h1>EXP1 vs EXP2 vs EXP3 comparison</h1>
  <p class="lead">EXP1 is the fixed 50-paper baseline. EXP2 applies a global similarity gate plus evidence/citation gating before regeneration. EXP3 uses a cached-band policy: below 0.25 abstain, 0.25 to 0.33 regenerate, and above 0.33 reuse the baseline answer.</p>

  <section class="cards">
    <div class="card"><div class="label">EXP1 summary quality</div><div class="value">{fmt_pct(exp1['summary_quality'])}</div><div class="hint">Baseline</div></div>
    <div class="card"><div class="label">EXP2 summary quality</div><div class="value">{fmt_pct(exp2['summary_quality'])}</div><div class="hint">Global gated regeneration</div></div>
    <div class="card"><div class="label">EXP3 summary quality</div><div class="value">{fmt_pct(exp3['summary_quality'])}</div><div class="hint">Cached-band policy</div></div>
    <div class="card"><div class="label">EXP1 hallucination-free</div><div class="value">{fmt_pct(exp1['hallucination_free'])}</div><div class="hint">Safe refusal baseline</div></div>
    <div class="card"><div class="label">EXP2 hallucination-free</div><div class="value">{fmt_pct(exp2['hallucination_free'])}</div><div class="hint">Most conservative</div></div>
    <div class="card"><div class="label">EXP3 hallucination-free</div><div class="value">{fmt_pct(exp3['hallucination_free'])}</div><div class="hint">Near-baseline safety</div></div>
  </section>

  <section class="panel">
    <h2>Three-axis comparison</h2>
    <p>EXP2 pushes the strongest safety gain, but EXP3 stays much closer to the baseline while still improving the application slice slightly.</p>
    <img src="exp1-exp2-exp3-three-axis.svg" alt="EXP1 EXP2 EXP3 three-axis comparison chart" />
  </section>

  <section class="panel">
    <h2>Trade-off comparison</h2>
    <p>EXP2 is the most aggressive safety policy. EXP3 is the balanced operating point: it saves generation work and stays near baseline quality.</p>
    <img src="exp1-exp2-exp3-tradeoff.svg" alt="EXP1 EXP2 EXP3 trade-off chart" />
  </section>

  <section class="panel">
    <h2>Metric table</h2>
    <table>
      <thead><tr><th>Metric</th><th>EXP1</th><th>EXP2</th><th>EXP3</th><th>Preferred direction</th></tr></thead>
      <tbody>
        <tr><td>Summary quality</td><td>{fmt_pct(exp1['summary_quality'])}</td><td>{fmt_pct(exp2['summary_quality'])}</td><td>{fmt_pct(exp3['summary_quality'])}</td><td>Higher</td></tr>
        <tr><td>Application quality</td><td>{fmt_pct(exp1['application_quality'])}</td><td>{fmt_pct(exp2['application_quality'])}</td><td>{fmt_pct(exp3['application_quality'])}</td><td>Higher</td></tr>
        <tr><td>Hallucination-free</td><td>{fmt_pct(exp1['hallucination_free'])}</td><td>{fmt_pct(exp2['hallucination_free'])}</td><td>{fmt_pct(exp3['hallucination_free'])}</td><td>Higher</td></tr>
        <tr><td>Unsafe answer rate</td><td>{fmt_pct(exp1['unsafe_answer_rate'])}</td><td>{fmt_pct(exp2['unsafe_answer_rate'])}</td><td>{fmt_pct(exp3['unsafe_answer_rate'])}</td><td>Lower</td></tr>
        <tr><td>Answerable accuracy (legacy)</td><td>{fmt_pct(exp1['answerable_accuracy'])}</td><td>{fmt_pct(exp2['answerable_accuracy'])}</td><td>{fmt_pct(exp3['answerable_accuracy'])}</td><td>Higher</td></tr>
        <tr><td>Average latency</td><td>{fmt_ms(exp1['avg_latency_ms'])}</td><td>{fmt_ms(exp2['avg_latency_ms'])}</td><td>{fmt_ms(exp3['avg_latency_ms'])}</td><td>Lower</td></tr>
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>Interpretation</h2>
    <table>
      <thead><tr><th>Experiment</th><th>What improved</th><th>What regressed</th><th>Overall read</th></tr></thead>
      <tbody>
        <tr><td>EXP1</td><td>Strong summary quality</td><td>Unsafe answers still high on irrelevant questions</td><td>Reference baseline</td></tr>
        <tr><td>EXP2</td><td>Best hallucination control and fastest latency</td><td>Application quality and answerable accuracy drop sharply</td><td>Too conservative as a global policy</td></tr>
        <tr><td>EXP3</td><td>Application quality edges above baseline while staying much safer than EXP1</td><td>Still slightly below EXP1 on summary quality and overall answerable accuracy</td><td>Best practical trade-off so far</td></tr>
      </tbody>
    </table>
  </section>
</body>
</html>
"""


def build_markdown(experiments: list[dict[str, Any]]) -> str:
    exp1, exp2, exp3 = experiments
    return "\n".join(
        [
            "# EXP1 vs EXP2 vs EXP3 comparison",
            "",
            "## Core metrics",
            f"- EXP1 summary quality: `{fmt_pct(exp1['summary_quality'])}`",
            f"- EXP2 summary quality: `{fmt_pct(exp2['summary_quality'])}`",
            f"- EXP3 summary quality: `{fmt_pct(exp3['summary_quality'])}`",
            f"- EXP1 application quality: `{fmt_pct(exp1['application_quality'])}`",
            f"- EXP2 application quality: `{fmt_pct(exp2['application_quality'])}`",
            f"- EXP3 application quality: `{fmt_pct(exp3['application_quality'])}`",
            f"- EXP1 hallucination-free: `{fmt_pct(exp1['hallucination_free'])}`",
            f"- EXP2 hallucination-free: `{fmt_pct(exp2['hallucination_free'])}`",
            f"- EXP3 hallucination-free: `{fmt_pct(exp3['hallucination_free'])}`",
            "",
            "## Trade-off summary",
            f"- Unsafe answer rate: `{fmt_pct(exp1['unsafe_answer_rate'])}` -> `{fmt_pct(exp2['unsafe_answer_rate'])}` -> `{fmt_pct(exp3['unsafe_answer_rate'])}`",
            f"- Legacy answerable accuracy: `{fmt_pct(exp1['answerable_accuracy'])}` -> `{fmt_pct(exp2['answerable_accuracy'])}` -> `{fmt_pct(exp3['answerable_accuracy'])}`",
            f"- Average latency: `{fmt_ms(exp1['avg_latency_ms'])}` -> `{fmt_ms(exp2['avg_latency_ms'])}` -> `{fmt_ms(exp3['avg_latency_ms'])}`",
            "",
            "## Interpretation",
            "- EXP2 improves safety the most, but it is too conservative.",
            "- EXP3 is the best balanced operating point among the three tested policies.",
        ]
    )


def main() -> None:
    baseline_payload = load_json(BASELINE_PATH)
    exp2_payload = load_json(EXP2_PATH)
    exp3_payload = load_json(EXP3_PATH)

    exp1 = extract_metrics("EXP1", baseline_payload, "summary")
    exp2 = extract_metrics("EXP2", exp2_payload, "experiment")
    exp3 = extract_metrics("EXP3", exp3_payload, "experiment")
    experiments = [exp1, exp2, exp3]

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    write_three_axis_svg(experiments, VIS_DIR / "exp1-exp2-exp3-three-axis.svg")
    write_tradeoff_svg(experiments, VIS_DIR / "exp1-exp2-exp3-tradeoff.svg")

    html_output = build_html(experiments)
    md_output = build_markdown(experiments)
    json_output = {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "visual_outputs": [
            str((VIS_DIR / "exp1-exp2-exp3-three-axis.svg").resolve()),
            str((VIS_DIR / "exp1-exp2-exp3-tradeoff.svg").resolve()),
            str((VIS_DIR / "exp1-exp2-comparison.html").resolve()),
        ],
    }

    (VIS_DIR / "exp1-exp2-comparison.html").write_text(html_output, encoding="utf-8")
    (VIS_DIR / "exp1-exp2-comparison.md").write_text(md_output, encoding="utf-8")
    (VIS_DIR / "exp1-exp2-comparison.json").write_text(
        json.dumps(json_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
