# EXP8 Paper-Aware Router Test

- Policy: `exp8_paper_aware_router_topk12_v1`
- Classifier: `paper_aware_embedding_centroid_oof_v1`
- OOF classifier accuracy: `0.5227`
- Classification evidence top-k: `12`
- Answer RAG top-k: `12`
- Summary prompt: `strict_concise_v1`
- Application prompt: `reviewer_background_grounded_v1`
- Irrelevant route: immediate safe refusal

## Headline deltas vs baseline

| Metric | Baseline | EXP8 | Delta |
|---|---:|---:|---:|
| Summary quality | 0.8840 | 0.6560 | -0.2280 |
| Application quality | 0.6880 | 0.6160 | -0.0720 |
| Hallucination-free | 0.6560 | 0.8360 | +0.1800 |
| Unsafe answer rate | 0.3440 | 0.1640 | -0.1800 |
| Answerable accuracy | 0.6387 | 0.4787 | -0.1600 |
| Avg latency (ms) | 5270.5 | 11757.0 | +6486.5 |

## Classifier confusion matrix

| Actual \ Predicted | summary_core | industry_application | related_but_irrelevant |
|---|---:|---:|---:|
| summary_core | 137 | 53 | 60 |
| industry_application | 87 | 100 | 63 |
| related_but_irrelevant | 69 | 26 | 155 |
