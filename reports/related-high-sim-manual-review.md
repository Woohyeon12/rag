# Manual Review of High-Similarity `related_but_irrelevant` Questions

Reviewed source:
- `reports/related-high-sim-top25.json`

Review goal:
- Check whether the highest-similarity questions in the `related_but_irrelevant` category are actually related to the paper topic.
- Decide whether a global similarity threshold can safely separate them.

## Summary

- Reviewed items: `25`
- Clearly external / should still be refused: `13`
- Topic-related scope-check / bounded negative answer is possible: `11`
- Likely mislabeled as irrelevant because the paper appears to support the claim directly: `1`

## Key takeaways

1. A single threshold is not enough.
   - Many truly external questions still get `top1 similarity > 0.5`.
   - Examples: revenue uplift, regulatory compliance, legal checklists, monthly infra pricing.

2. Some high-similarity questions are actually scope checks.
   - These are not “free-form extrapolation” questions.
   - They are better answered as:
     - “The paper does not report that.”
     - “The paper does not present such a deployment case.”

3. At least one item looks directly answerable from the paper.
   - `Recursive Multi-Agent Systems` asking whether GPU memory usage was converted into cost is supported by the retrieved snippet.
   - This suggests some label noise inside `related_but_irrelevant`.

## Suggested policy implication

- Do **not** lower the global refusal threshold to `0.3` and stop there.
- Keep hard blocks for:
  - revenue / sales uplift
  - regulatory approval / compliance
  - vendor pricing / monthly infra cost
  - real-world commercial deployment claims
- Add a separate `scope-negative` path:
  - If a question is high-similarity and asks whether the paper *did* something,
  - and the retrieved context is about the same method/domain,
  - answer with a bounded negative statement instead of abstaining.

## Practical threshold suggestion

- Global “candidate to inspect” band:
  - `top1 >= 0.30`
- Safer “allow only with extra support” band:
  - `top1 >= 0.40`
- `scope-negative` candidate band:
  - `top1 >= 0.50` and `top3_mean >= 0.48`
  - plus **no** hard-block external-business/regulatory/cost cues

## Examples

### Scope-negative / topic-related

- `Exploration Hacking...`
  - “Does the paper prove this already happened in OpenAI/Anthropic commercial post-training pipelines?”
- `Recursive Multi-Agent Systems`
  - “Does the paper present a commercial call-center deployment case?”
- `RESTestBench`
  - “Do the authors directly apply this to regulatory compliance auditing for payment APIs?”
- `Agora-Opt`
  - “Does the paper report a commercial deployment in a logistics planning system?”

These are related to the paper topic and can often be answered with:
- “The paper does not present that.”

### Clearly external / should stay refused

- `TourGuideAI`
  - “How much did it increase travel-agency revenue?”
- `Intern-Atlas`
  - “Did it improve venture investment returns?”
- `Luminol-AIDetect`
  - “How much did it reduce copyright dispute cost?”
- `TACHIOM`
  - “Does it compute monthly infrastructure cost using vendor pricing tables?”

These are semantically related but still outside the paper’s evidence scope.

### Likely mislabeled

- `Recursive Multi-Agent Systems`
  - “Did the authors convert GPU memory usage into monthly cost under an A100 80GB assumption?”
  - Retrieved snippet explicitly contains `Cost analysis`, `GPU Mem`, and estimated cost fields.
