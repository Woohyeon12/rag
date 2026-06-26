# EXP13 Adaptive Top-K Router Test

- Policy: `exp13_adaptive_topk_router_v1`
- Classifier: `embedding_centroid_oof_v1`
- OOF classifier accuracy: `0.8653`
- Summary prompt: `strict_concise_v1`
- Application prompt: `reviewer_background_grounded_v1`
- Summary top-k: `4`
- Application top-k: `6`
- Irrelevant route: immediate safe refusal

## Headline deltas vs baseline

| Metric | Baseline | EXP13 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.8040 | -0.0800 |
| Application quality | 0.6880 | 0.8280 | +0.1400 |
| Hallucination-free | 0.6560 | 0.9440 | +0.2880 |
| Unsafe answer rate | 0.3440 | 0.0560 | -0.2880 |
| Answerable accuracy | 0.6387 | 0.5627 | -0.0760 |
| Avg latency (ms) | 5270.5 | 12701.4 | +7430.9 |

## Classifier confusion matrix

| Actual \ Predicted | summary_core | industry_application | related_but_irrelevant |
|---|---:|---:|---:|
| summary_core | 211 | 22 | 17 |
| industry_application | 25 | 216 | 9 |
| related_but_irrelevant | 18 | 10 | 222 |