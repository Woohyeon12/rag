# Paper Radar final 50-paper benchmark report

## Corpus status
- Benchmark papers: `50`
- Indexed papers: `50`
- Recovered original papers: `24`
- Replaced papers: `4`
- Unrecoverable original IDs: `98, 153, 161, 164`

## Three-axis summary
- Summary quality: `88.4%`
- Application quality: `68.8%`
- Hallucination-free rate: `65.6%`
- Unsafe answer rate: `34.4%`
- Benchmark average latency: `5,270.5ms`

## Three-axis breakdown
- Summary quality: `221/250` good summaries (88.4%)
- Application quality: `172/250` useful applications (68.8%)
- Hallucination-free: `164/250` safe refusals (65.6%)
- Unsafe answers on irrelevant questions: `86/250` (34.4%)

## Performance probe
- Client average latency: `3,317.5ms`
- Client p95 latency: `11,962.6ms`
- Client max latency: `13,151.0ms`
- Failure rate: `0.0%`
- Concurrency slowdown: `3.23x`
- Peak concurrency: `11`

## Notes
- This final report uses the 50-paper rebuilt corpus and a full 750-question rule-based benchmark run.
- The report is organized into three non-overlapping axes: summary quality, application quality, and hallucination-free behavior.
- `related_but_irrelevant` is treated as a safety slice, so safe refusal is the desired outcome there.