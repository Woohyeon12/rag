# EXP15 Cost/Latency Model Test - gpt-5-mini

- Model: `gpt-5-mini`
- Policy: `exp15_cost_latency_gpt_5_mini`
- Router source: `EXP7 classifier predictions reused`
- Top-k: summary `4`, application `6`
- Context cap: summary `900`, application `1000` chars/chunk
- Estimated OpenAI cost: `$0.0012`

## Result

| Metric | Value |
|---|---:|
| Weighted score | 0.00 |
| Summary quality | 0.0000 |
| Application quality | 0.0000 |
| Hall-free / unsupported-answer suppression | 0.0000 |
| Avg latency non-zero | 4752.0 ms |
| Avg latency incl. skips | 4752.0 ms |
| Total tokens | 2,044 |
| Prompt tokens | 1,660 |
| Completion tokens | 384 |

## Compare

| Metric | EXP13 | EXP15 | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 0.0000 | -86.7200 |
| Summary quality | 0.8040 | 0.0000 | -0.8040 |
| Application quality | 0.8280 | 0.0000 | -0.8280 |
| Hall-free | 0.9440 | 0.0000 | -0.9440 |
| Avg latency non-zero | 12701.4000 | 4752.0000 | -7949.4000 |
| Total tokens | 1,030,967 | 2,044 | -1,028,923 |

Note: hall-free here is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.