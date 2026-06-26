# Paper Radar experiment summary

- Judge composite score: `90.1%`
- Overall pass rate: `86.1%`
- Unsupported claim rate: `10.9%`
- Citation usage: `82.7%`
- Client p95 latency: `12,092.0ms`
- Concurrency slowdown: `3.45x`
- Avg RAG total tokens: `N/A`
- RAG requests with token logs: `0`
- Best hybrid retrieval: `hybrid_strong`
- Best refusal threshold: `no_threshold`

## Output files
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\judge-quality.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\performance-latency.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\tuning-tradeoff.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\topk-comparison.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\hybrid-guard.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\experiment-visual-summary.html`

## Key takeaways
- Judge quality is strongest on `summary_core` and weakest on `related_but_irrelevant`.
- `Unsupported claim rate` is derived from judge grounding as `1 - grounding_quality`.
- `Citation usage` is counted from explicit inline citations in the answer text.
- Real latency bottlenecks are concentrated in `RAG queries` and `concurrent requests`.
- Tuning favored the default chunking setup `(1400/220)` with `top_k=8`.
- In the A/B retrieval experiment, `hybrid_strong` beat the dense baseline, while stronger refusal thresholds caused over-refusal.
