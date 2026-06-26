# Baseline k=4..16 integrated visualization

## Baseline candidate
- Prompt preset: `strict_concise_v1`
- Chunk / overlap: `1400 / 220`
- Selected top_k candidate: `k=12`
- k=12 weighted score: `87.20`
- k=12 p95 / p99: `15.0s` / `17.8s`

## Connected top-k path
| k | scope | pass | weighted | avg | p95 | p99 | max |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 36Q top-k calibration | 58.3% | n/a | 5.3s | n/a | n/a | 10.8s |
| 6 | 36Q top-k calibration | 58.3% | n/a | 6.0s | n/a | n/a | 18.0s |
| 8 | 150Q full top-k sweep | 64.0% | 85.0% | 10.9s | 18.0s | 24.0s | 26.3s |
| 12 | 150Q full top-k sweep | 63.3% | 87.2% | 10.7s | 15.0s | 17.8s | 20.8s |
| 16 | 150Q full top-k sweep | 67.3% | 85.2% | 11.1s | 16.7s | 27.4s | 73.1s |

## Full-run experiment ranking

- EXP7: `87.08` (S 82.0%, A 82.4%, H 94.4%, avg 11.7s)
- EXP8: `86.40` (S 81.6%, A 83.2%, H 92.4%, avg 13.0s)
- EXP3: `73.92` (S 87.6%, A 69.2%, H 67.2%, avg 2.9s)
- EXP1: `73.40` (S 88.4%, A 68.8%, H 65.6%, avg 5.3s)
- EXP2: `72.72` (S 83.2%, A 45.6%, H 85.2%, avg 2.3s)
- EXP5: `72.28` (S 83.2%, A 72.4%, H 64.0%, avg 10.1s)
- EXP6: `66.60` (S 89.6%, A 86.0%, H 34.8%, avg 11.0s)
- EXP4: `64.16` (S 88.8%, A 87.2%, H 28.4%, avg 11.4s)

## Outputs

- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated.svg`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated.html`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated.json`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated.md`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated.png`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated-check1.png`
- `C:\Users\서우현\Documents\Codex\2026-04-29-ai\reports\visualizations\baseline-k4-k16-integrated-check2.png`
