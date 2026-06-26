# EXP15 Cost/Latency Model Test - gpt-4.1-mini

- Model: `gpt-4.1-mini`
- Policy: `exp15_cost_latency_gpt_4_1_mini`
- Router source: `EXP7 classifier predictions reused`
- Top-k: summary `4`, application `6`
- Context cap: summary `900`, application `1000` chars/chunk
- Estimated OpenAI cost: `$0.001`

## Result

| Metric | Value |
|---|---:|
| Weighted score | 30.00 |
| Summary quality | 1.0000 |
| Application quality | 0.0000 |
| Hall-free / unsupported-answer suppression | 0.0000 |
| Avg latency non-zero | 4160.0 ms |
| Avg latency incl. skips | 4160.0 ms |
| Total tokens | 1,872 |
| Prompt tokens | 1,662 |
| Completion tokens | 210 |

## Compare

| Metric | EXP13 | EXP15 | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 30.0000 | -56.7200 |
| Summary quality | 0.8040 | 1.0000 | +0.1960 |
| Application quality | 0.8280 | 0.0000 | -0.8280 |
| Hall-free | 0.9440 | 0.0000 | -0.9440 |
| Avg latency non-zero | 12701.4000 | 4160.0000 | -8541.4000 |
| Total tokens | 1,030,967 | 1,872 | -1,029,095 |

Note: hall-free here is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.