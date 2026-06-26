# Benchmark Question Similarity Distribution

These stats compare each benchmark question against the indexed full-text chunks of its own target paper.

## Scope

- Papers: 50
- Questions: 750
- Backend key: `openai:text-embedding-3-small:1536`

## Overall

| Feature | Min | Mean | P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| top1 similarity | 0.0893 | 0.4021 | 0.3958 | 0.6131 | 0.6711 | 0.7284 |
| top3 mean similarity | 0.0722 | 0.3880 | 0.3812 | 0.5958 | 0.6597 | 0.7078 |
| all chunk mean similarity | 0.0080 | 0.2765 | 0.2728 | 0.4294 | 0.4854 | 0.5220 |

## By Category

| Category | N | Top1 mean | Top1 p95 | Top1 p99 | Top1 min | Top1 max |
|---|---:|---:|---:|---:|---:|---:|
| industry_application | 250 | 0.3938 | 0.5622 | 0.5888 | 0.1851 | 0.6449 |
| related_but_irrelevant | 250 | 0.3234 | 0.4906 | 0.5711 | 0.0893 | 0.6082 |
| summary_core | 250 | 0.4890 | 0.6597 | 0.7131 | 0.2124 | 0.7284 |

## Interpretation

- `top1 similarity`: best-matching chunk score for each question
- `top3 mean similarity`: average score of the top 3 matching chunks
- `all chunk mean similarity`: average score across all chunks of the target paper