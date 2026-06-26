# EXP14 EXP13 Model-Only Ablation

- Model: `gpt-5-mini`
- Changed variable: generation model only
- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping
- OpenAI regenerated rows: `450`
- Estimated cost: `$0.9927`

| Metric | EXP13 | This run | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 71.3200 | -15.4000 |
| Summary quality | 0.8040 | 0.7320 | -0.0720 |
| Application quality | 0.8280 | 0.3440 | -0.4840 |
| Hall-free / suppression | 0.9440 | 0.9760 | +0.0320 |
| Avg latency non-zero ms | 12701.4000 | 10885.7000 | -1815.7000 |
| Avg latency incl skips ms | 7620.8000 | 7286.2000 | -334.6000 |
| Total tokens | 1,030,967 | 1,211,370 | +180,403 |

Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.