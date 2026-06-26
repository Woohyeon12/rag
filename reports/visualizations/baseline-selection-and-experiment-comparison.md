# Baseline selection and experiment comparison

## Core baseline lock
- Prompt preset winner: `strict_concise_v1`
- Chunk / overlap: `1400 / 220`

## Top-k sample sweep
- Best weighted score: `k=12` -> `87.20`
- k=8: summary `96.0%`, application `78.0%`, hallucination-free `82.0%`, p95 `17,974.6ms`, p99 `24,001.9ms`
- k=12: summary `96.0%`, application `80.0%`, hallucination-free `86.0%`, p95 `14,963.7ms`, p99 `17,754.4ms`
- k=16: summary `96.0%`, application `84.0%`, hallucination-free `78.0%`, p95 `16,713.3ms`, p99 `27,439.8ms`

## Weighted score ranking (3:3:4)
- EXP7: `87.08` (S `82.0%`, A `82.4%`, H `94.4%`)
- EXP8: `86.40` (S `81.6%`, A `83.2%`, H `92.4%`)
- EXP3: `73.92` (S `87.6%`, A `69.2%`, H `67.2%`)
- EXP1: `73.40` (S `88.4%`, A `68.8%`, H `65.6%`)
- EXP2: `72.72` (S `83.2%`, A `45.6%`, H `85.2%`)
- EXP5: `72.28` (S `83.2%`, A `72.4%`, H `64.0%`)
- EXP6: `66.60` (S `89.6%`, A `86.0%`, H `34.8%`)
- EXP4: `64.16` (S `88.8%`, A `87.2%`, H `28.4%`)
