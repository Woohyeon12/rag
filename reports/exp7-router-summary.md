# EXP7 Question Router Test

- Policy: `exp7_router_centroid_oof_v1`
- Classifier: `embedding_centroid_oof_v1`
- OOF classifier accuracy: `0.8653`
- Summary prompt: `strict_concise_v1`
- Application prompt: `reviewer_background_grounded_v1`
- Irrelevant route: immediate safe refusal

## Headline deltas vs baseline

| Metric | Baseline | EXP7 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.8200 | -0.0640 |
| Application quality | 0.6880 | 0.8240 | +0.1360 |
| Hallucination-free | 0.6560 | 0.9440 | +0.2880 |
| Unsafe answer rate | 0.3440 | 0.0560 | -0.2880 |
| Answerable accuracy | 0.6387 | 0.5667 | -0.0720 |
| Avg latency (ms) | 5270.5 | 11739.6 | +6469.1 |

## Classifier confusion matrix

| Actual \ Predicted | summary_core | industry_application | related_but_irrelevant |
|---|---:|---:|---:|
| summary_core | 211 | 22 | 17 |
| industry_application | 25 | 216 | 9 |
| related_but_irrelevant | 18 | 10 | 222 |