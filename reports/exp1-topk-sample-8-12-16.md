# EXP1 Top-k Sample Sweep

- Prompt preset: `strict_concise_v1`
- Sample size: `150` questions (`50` per category)
- Categories: `industry_application, related_but_irrelevant, summary_core`

## Comparison

| top_k | Summary | Application | Hallucination-free | Unsafe answer | Answerable | Citation | Avg latency (ms) | Total tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.9600 | 0.7800 | 0.8200 | 0.1800 | 0.6400 | 0.8667 | 10926.4 | 415693 |
| 12 | 0.9600 | 0.8000 | 0.8600 | 0.1400 | 0.6333 | 0.8733 | 10747.4 | 602035 |
| 16 | 0.9600 | 0.8400 | 0.7800 | 0.2200 | 0.6733 | 0.8667 | 11059.8 | 787611 |

## Highlights

- Best answerable accuracy: `top_k=16` (0.6733)
- Best hallucination-free: `top_k=12` (0.8600)
- Lowest token usage: `top_k=8` (415693)
