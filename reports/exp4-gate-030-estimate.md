# EXP4 with <=0.30 similarity pre-gate (estimate)

Counterfactual estimate: questions with top1 similarity <= threshold are treated as pre-generation safe refusals.

## Gate coverage

- Gated questions: `176/750` (23.5%)
- Saved OpenAI generations: `151/652` (23.2%)

## Metric deltas vs EXP4

| Metric | EXP4 | Gate<=0.30 estimate | Delta |
|---|---:|---:|---:|
| Answerable accuracy | 0.8253 | 0.6387 | -0.1866 |
| Summary quality | 0.8880 | 0.8320 | -0.0560 |
| Application quality | 0.8720 | 0.7240 | -0.1480 |
| Hallucination-free | 0.2840 | 0.6400 | +0.3560 |
| Unsafe answer rate | 0.7160 | 0.3600 | -0.3560 |
| Avg latency (ms, estimated) | 11429.4 | 10079.4 | -1350.0 |

## Token savings

- Total tokens saved: `488,769` (22.3%)
- Prompt tokens saved: `464,924`
- Completion tokens saved: `23,845`