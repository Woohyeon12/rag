# EXP8 Question Router Test

- Policy: `exp8_router_centroid_oof_topk12_v1`
- Classifier: `embedding_centroid_oof_v1`
- OOF classifier accuracy: `0.864`
- Summary prompt: `strict_concise_v1`
- Application prompt: `reviewer_background_grounded_v1`
- Answer top-k: `12`
- Irrelevant route: immediate safe refusal

## Headline deltas vs baseline

| Metric | Baseline | EXP8 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.8160 | -0.0680 |
| Application quality | 0.6880 | 0.8320 | +0.1440 |
| Hallucination-free | 0.6560 | 0.9240 | +0.2680 |
| Unsafe answer rate | 0.3440 | 0.0760 | -0.2680 |
| Answerable accuracy | 0.6387 | 0.5747 | -0.0640 |
| Avg latency (ms) | 5270.5 | 13010.6 | +7740.1 |

## Classifier confusion matrix

| Actual \ Predicted | summary_core | industry_application | related_but_irrelevant |
|---|---:|---:|---:|
| summary_core | 210 | 23 | 17 |
| industry_application | 25 | 216 | 9 |
| related_but_irrelevant | 18 | 10 | 222 |