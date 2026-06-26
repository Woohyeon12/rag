# EXP14 EXP13 Model-Only Ablation

- Model: `gpt-5-mini`
- Changed variable: generation model only
- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping
- OpenAI regenerated rows: `9`
- Estimated cost: `$0.0216`

| Metric | EXP13 | This run | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 49.9200 | -36.8000 |
| Summary quality | 0.8040 | 0.0952 | -0.7088 |
| Application quality | 0.8280 | 0.2353 | -0.5927 |
| Hall-free / suppression | 0.9440 | 1.0000 | +0.0560 |
| Avg latency non-zero ms | 12701.4000 | 7337.2000 | -5364.2000 |
| Avg latency incl skips ms | 7620.8000 | 338.6000 | -7282.2000 |
| Total tokens | 1,030,967 | 29,335 | -1,001,632 |

Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.