# EXP12 Compressed Router Test

- Policy: `exp12_compressed_router_v1`
- Classifier: `embedding_centroid_oof_v1`
- OOF classifier accuracy: `0.8667`
- Summary prompt: `strict_concise_compressed_v1`
- Application prompt: `reviewer_background_compressed_v1`
- Summary answer cap: `170 chars / 2 sentences`
- Application answer cap: `190 chars / 2 sentences`
- Answer top-k: `8`
- Irrelevant route: immediate safe refusal

## Headline deltas vs baseline

| Metric | Baseline | EXP12 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.8200 | -0.0640 |
| Application quality | 0.6880 | 0.7480 | +0.0600 |
| Hallucination-free | 0.6560 | 0.9240 | +0.2680 |
| Unsafe answer rate | 0.3440 | 0.0760 | -0.2680 |
| Answerable accuracy | 0.6387 | 0.5480 | -0.0907 |
| Avg latency (ms) | 5270.5 | 12512.1 | +7241.6 |

## Classifier confusion matrix

| Actual \ Predicted | summary_core | industry_application | related_but_irrelevant |
|---|---:|---:|---:|
| summary_core | 211 | 23 | 16 |
| industry_application | 24 | 217 | 9 |
| related_but_irrelevant | 18 | 10 | 222 |