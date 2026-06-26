# EXP14 EXP13 Model-Only Ablation

- Model: `gpt-5-mini`
- Changed variable: generation model only
- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping
- OpenAI regenerated rows: `0`
- Estimated cost: `$0.0`

| Metric | EXP13 | This run | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 40.0000 | -46.7200 |
| Summary quality | 0.8040 | 0.0000 | -0.8040 |
| Application quality | 0.8280 | 0.0000 | -0.8280 |
| Hall-free / suppression | 0.9440 | 1.0000 | +0.0560 |
| Avg latency incl skips ms | 7620.8000 | 0.0000 | -7620.8000 |
| Total tokens | 1,030,967 | 0 | -1,030,967 |

Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.