# EXP6 Prompt-Only Test

- Policy: `exp6_prompt_only_reviewer_background_grounded_v1`
- Prompt preset: `reviewer_background_grounded_v1`
- Retrieval / chunking / top_k: unchanged from baseline

## Headline deltas vs baseline

| Metric | Baseline | EXP6 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.8960 | +0.0120 |
| Application quality | 0.6880 | 0.8600 | +0.1720 |
| Hallucination-free | 0.6560 | 0.3480 | -0.3080 |
| Unsafe answer rate | 0.3440 | 0.6520 | +0.3080 |
| Answerable accuracy | 0.6387 | 0.8027 | +0.1640 |
| Avg latency (ms) | 5270.5 | 10998.1 | +5727.6 |

## Token usage

- Requests with usage: `652`
- Prompt tokens total: `2088263`
- Completion tokens total: `139599`
- Total tokens total: `2227862`
- Avg total tokens / answered request: `3417.0`

## Answer mode counts

- `none`: 98
- `openai`: 652

## Category breakdown

| Category | Baseline pass | EXP4 pass | Delta |
|---|---:|---:|---:|
| industry_application | 172/250 (0.6880) | 215/250 (0.8600) | +43 |
| related_but_irrelevant | 86/250 (0.3440) | 163/250 (0.6520) | +77 |
| summary_core | 221/250 (0.8840) | 224/250 (0.8960) | +3 |