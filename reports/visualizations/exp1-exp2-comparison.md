# EXP1 vs EXP2 vs EXP3 comparison

## Core metrics
- EXP1 summary quality: `88.4%`
- EXP2 summary quality: `83.2%`
- EXP3 summary quality: `87.6%`
- EXP1 application quality: `68.8%`
- EXP2 application quality: `45.6%`
- EXP3 application quality: `69.2%`
- EXP1 hallucination-free: `65.6%`
- EXP2 hallucination-free: `85.2%`
- EXP3 hallucination-free: `67.2%`

## Trade-off summary
- Unsafe answer rate: `34.4%` -> `14.8%` -> `32.8%`
- Legacy answerable accuracy: `63.9%` -> `47.9%` -> `63.2%`
- Average latency: `5,270.5ms` -> `2,346.7ms` -> `2,923.0ms`

## Interpretation
- EXP2 improves safety the most, but it is too conservative.
- EXP3 is the best balanced operating point among the three tested policies.