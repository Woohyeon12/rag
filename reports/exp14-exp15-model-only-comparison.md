# EXP14/EXP15 Model-only Comparison vs EXP13

EXP14/EXP15 reuse EXP13 router predictions, adaptive top-k, skip/none rows, and evaluation bookkeeping; only generated openai rows were regenerated with the target model.

| Exp | Model | Score | Delta Score | Summary | App | Hall-free | Latency all | Latency nonzero | Tokens | Delta Tokens | Est. cost | Delta Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP13 | gpt-5.2 | 86.72 | +0.00 | 0.804 | 0.828 | 0.944 | 8.50s | 12.70s | 1,030,967 | +0.0% | $2.9140 | +0.0% |
| EXP14 | gpt-5-mini | 71.32 | -15.40 | 0.732 | 0.344 | 0.976 | 7.29s | 10.89s | 1,211,370 | +17.5% | $0.9927 | -65.9% |
| EXP15 | gpt-4.1-mini | 85.44 | -1.28 | 0.832 | 0.784 | 0.924 | 3.68s | 5.50s | 926,097 | -10.2% | $0.5006 | -82.8% |

Interpretation:
- EXP14(gpt-5-mini): hall-free improved, but application quality collapsed and completion tokens increased; not suitable as final candidate under this prompt/eval setup.
- EXP15(gpt-4.1-mini): score drop is small (-1.28p), latency roughly halves, tokens/cost decrease; best cost-latency candidate.

Note: hall-free is unsupported-answer suppression for related/irrelevant questions, not proof of zero hallucination.
