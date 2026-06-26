# EXP4 with <=0.25 similarity pre-gate (estimate)

Counterfactual estimate: questions with top1 similarity <= threshold are treated as pre-generation safe refusals.

## Gate coverage

- Gated questions: `79/750` (10.5%)
- Saved OpenAI generations: `67/652` (10.3%)

## Metric deltas vs EXP4

| Metric | EXP4 | Gate<=0.25 estimate | Delta |
|---|---:|---:|---:|
| Answerable accuracy | 0.8253 | 0.7427 | -0.0826 |
| Summary quality | 0.8880 | 0.8720 | -0.0160 |
| Application quality | 0.8720 | 0.8120 | -0.0600 |
| Hallucination-free | 0.2840 | 0.4560 | +0.1720 |
| Unsafe answer rate | 0.7160 | 0.5440 | -0.1720 |
| Avg latency (ms, estimated) | 11429.4 | 10863.7 | -565.7 |

## Token savings

- Total tokens saved: `211,173` (9.6%)
- Prompt tokens saved: `200,871`
- Completion tokens saved: `10,302`