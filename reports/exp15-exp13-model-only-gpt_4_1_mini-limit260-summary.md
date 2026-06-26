# EXP15 EXP13 Model-Only Ablation

- Model: `gpt-4.1-mini`
- Changed variable: generation model only
- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping
- OpenAI regenerated rows: `9`
- Estimated cost: `$0.0125`

| Metric | EXP13 | This run | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 55.2100 | -31.5100 |
| Summary quality | 0.8040 | 0.0952 | -0.7088 |
| Application quality | 0.8280 | 0.4118 | -0.4162 |
| Hall-free / suppression | 0.9440 | 1.0000 | +0.0560 |
| Avg latency non-zero ms | 12701.4000 | 5451.4000 | -7250.0000 |
| Avg latency incl skips ms | 7620.8000 | 251.6000 | -7369.2000 |
| Total tokens | 1,030,967 | 23,677 | -1,007,290 |

Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.