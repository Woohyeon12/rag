# RAGAS Sample Evaluation

- Source items: `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\exp7-router-items.json`
- Sample: summary `100`, application `100`
- Judge model: `gpt-4.1-mini`
- Embedding model: `text-embedding-3-small`
- Retrieval top-k: `8`
- Context max chars per chunk: `1400`
- Metrics: faithfulness, answer relevancy, LLM context precision without reference

## Category Summary

| Category | Status pass | Abstention | Faithfulness | Answer relevancy | Context precision |
|---|---:|---:|---:|---:|---:|
| summary | 0.8200 | 0.1800 | 0.7482 | 0.4973 | 0.8177 |
| application | 0.8100 | 0.1900 | 0.6232 | 0.3212 | 0.7063 |
| overall | 0.8150 | 0.1850 | 0.6857 | 0.4092 | 0.7620 |

## Answered-Only Reference

| Category | Answered rows | Faithfulness | Answer relevancy | Context precision |
|---|---:|---:|---:|---:|
| summary | 82 / 100 | 0.9003 | 0.5716 | 0.8988 |
| application | 81 / 100 | 0.7595 | 0.3558 | 0.7264 |
| overall | 163 / 200 | 0.8303 | 0.4643 | 0.8131 |

## Notes

- Related/irrelevant questions are excluded; hall-free is already evaluated separately.
- No gold reference answers were available, so reference-dependent RAGAS metrics were not used.
- Existing EXP answers were reused. Only retrieval contexts were reconstructed for RAGAS.
