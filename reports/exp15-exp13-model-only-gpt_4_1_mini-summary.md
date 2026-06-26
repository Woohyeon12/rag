# EXP15 EXP13 Model-Only Ablation

- Model: `gpt-4.1-mini`
- Changed variable: generation model only
- Reused from EXP13: router predictions, adaptive top-k, skip/none rows, evaluation bookkeeping
- OpenAI regenerated rows: `450`
- Estimated cost: `$0.5006`

| Metric | EXP13 | This run | Delta |
|---|---:|---:|---:|
| Weighted score | 86.7200 | 85.4400 | -1.2800 |
| Summary quality | 0.8040 | 0.8320 | +0.0280 |
| Application quality | 0.8280 | 0.7840 | -0.0440 |
| Hall-free / suppression | 0.9440 | 0.9240 | -0.0200 |
| Avg latency non-zero ms | 12701.4000 | 5503.5000 | -7197.9000 |
| Avg latency incl skips ms | 7620.8000 | 3683.7000 | -3937.1000 |
| Total tokens | 1,030,967 | 926,097 | -104,870 |

Note: hall-free is an unsupported-answer suppression metric for related/irrelevant questions, not proof of zero hallucination.